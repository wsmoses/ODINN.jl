
function VJP_λ_∂SIA∂H(VJPMode::DiscreteVJP, λ, H, θ, simulation::Simulation, t)
    λ_∂f∂H = VJP_λ_∂SIA∂H_discrete(λ, H, θ, simulation, t)
    λ_MB = λ_∂ṁ∂H(simulation.parameters.UDE.grad.MB_VJP, λ, H, simulation, t)
    return λ_∂f∂H .+ λ_MB, nothing
end

function VJP_λ_∂SIA∂H(VJPMode::ContinuousVJP, λ, H, θ, simulation::Simulation, t)
    λ_∂f∂H = VJP_λ_∂SIA∂H_continuous(λ, H, θ, simulation, t)
    λ_MB = λ_∂ṁ∂H(simulation.parameters.UDE.grad.MB_VJP, λ, H, simulation, t)
    return λ_∂f∂H .+ λ_MB, nothing
end

function VJP_λ_∂SIA∂H(VJPMode::EnzymeVJP, λ, H, θ, simulation::Simulation, t)
    dH_H = Enzyme.make_zero(H)
    λ_∂f∂H = Enzyme.make_zero(H)
    _simulation = Enzyme.make_zero(simulation)
    _θ = Enzyme.make_zero(θ)

    λH = deepcopy(λ) # Need to copy because Enzyme changes the backward gradient in-place
    Enzyme.autodiff(
        EnzymeCore.Reverse, SIA2D_UDE!, Const,
        Duplicated(θ, _θ),
        Duplicated(dH_H, λH),
        Duplicated(H, λ_∂f∂H),
        Duplicated(simulation, _simulation),
        Const(t)
    )
    return λ_∂f∂H, dH_H
end

function VJP_λ_∂SIA∂θ(VJPMode::DiscreteVJP, λ, H, θ, dH_H, simulation::Simulation, t)
    λ_∂f∂θ = VJP_λ_∂SIA∂θ_discrete(λ, H, θ, simulation, t)
    return λ_∂f∂θ
end

function VJP_λ_∂SIA∂θ(VJPMode::ContinuousVJP, λ, H, θ, dH_H, simulation::Simulation, t)
    λ_∂f∂θ = VJP_λ_∂SIA∂θ_continuous(λ, H, θ, simulation, t)
    return λ_∂f∂θ
end

function VJP_λ_∂SIA∂θ(VJPMode::EnzymeVJP, λ, H, θ, dH_H, simulation::Simulation, t)
    λ_∂f∂θ = Enzyme.make_zero(θ)
    _simulation = Enzyme.make_zero(simulation)

    dH_λ = Enzyme.make_zero(H)
    λθ = deepcopy(λ) # Need to copy because Enzyme changes the backward gradient in-place
    Enzyme.autodiff(
        EnzymeCore.Reverse, SIA2D_UDE!, Const,
        Duplicated(θ, λ_∂f∂θ),
        Duplicated(dH_λ, λθ),
        Const(H),
        Duplicated(simulation, _simulation),
        Const(t)
    )
    # Run simple test that both closures are computing the same primal
    if !isnothing(dH_H)
        @assert dH_H ≈ dH_λ "Result from forward pass needs to coincide for both closures when computing the pullback."
    end
    return λ_∂f∂θ
end

function VJP_λ_∂surface_V∂H(VJPMode::DiscreteVJP, λx, λy, H, θ, simulation, t)
    λ_∂V∂H = VJP_λ_∂surface_V∂H_discrete(λx, λy, H, θ, simulation, t)
    return λ_∂V∂H, nothing
end

function VJP_λ_∂surface_V∂θ(VJPMode::DiscreteVJP, λx, λy, H, θ, simulation, t)
    λ_∂V∂H = VJP_λ_∂surface_V∂θ_discrete(λx, λy, H, θ, simulation, t)
    return λ_∂V∂H, nothing
end

"""
    λ_∂ṁ∂H(VJPMode::AbstractVJPMethod, λ, H, simulation::Simulation, t)

Contribution of the mass balance source term to the vector-Jacobian product of the ice flow
right hand side.

The mass balance rate at a cell depends only on that cell's ice thickness, so its Jacobian is
diagonal and the product is an elementwise multiplication. Returns zero when the mass balance
is not evaluated in the right hand side. The Enzyme VJP differentiates the right hand side
directly and so already accounts for this term.

Dispatches on the mass balance VJP method so that `NoVJP` drops the elevation feedback. That
is what a negative control for the gradient tests needs: a threshold worth having is one the
feedback-free gradient fails.
"""
λ_∂ṁ∂H(::NoVJP, λ, H, simulation::Simulation, t) = zero(λ)

function λ_∂ṁ∂H(::AbstractVJPMethod, λ, H, simulation::Simulation, t)
    mb_cache = simulation.cache.mass_balance
    mb_cache_active(mb_cache) || return zero(λ)

    glacier_idx = simulation.cache.iceflow.glacier_idx
    glacier = simulation.glaciers[glacier_idx]
    mb_model = get_mb_model(simulation.model.mass_balance, glacier_idx)

    ∂ṁ = similar(H)
    MB_rate_∂H!(∂ṁ, H, mb_cache, mb_model, glacier, t)
    return ∂ṁ .* λ
end

function MB_wrapper!(MB, H, simulation, glacier, mb_model, step)
    cache = simulation.cache
    glacier.S .= glacier.B .+ H

    # Below we call the functions that are inside MB_timestep! manually
    # This is because get_cumulative_climate! cannot be differentiated with Enzyme, so it is called beforehand in the VJP function to retrieve the cumulative climate
    downscale_2D_climate!(glacier; temp_bias = get_temp_bias(mb_model))
    cache.iceflow.MB .= compute_MB(mb_model, glacier.climate.climate_2D_step, step)

    apply_MB_mask!(H, cache.iceflow)
    MB .= simulation.cache.iceflow.MB
end
function VJP_λ_∂MB∂H(VJPMode::EnzymeVJP, λ, H, simulation::Simulation, glacier, t)
    step_MB = simulation.parameters.simulation.step_MB
    # Differentiation of get_cumulative_climate! with Enzyme yields an error
    # Since it isn't involved in the gradient computation (doesn't depend on H), it can be computed beforehand
    get_cumulative_climate!(glacier.climate, t, step_MB)

    # Select the (possibly per-glacier) MB model outside the differentiated region
    mb_model = get_mb_model(
        simulation.model.mass_balance, simulation.cache.iceflow.glacier_idx)

    _simulation = Enzyme.make_zero(simulation)
    _glacier = Enzyme.make_zero(glacier)
    _H = deepcopy(H) # Copy H since it is modified in-place
    λ_∂MB∂H = Enzyme.make_zero(H)
    MB = Enzyme.make_zero(H)
    λH = deepcopy(λ) # Need to copy because Enzyme changes the backward gradient in-place
    Enzyme.autodiff(
        EnzymeCore.Reverse, MB_wrapper!, Const,
        Duplicated(MB, λH),
        Duplicated(_H, λ_∂MB∂H),
        Duplicated(simulation, _simulation),
        Duplicated(glacier, _glacier),
        Const(mb_model),
        Const(step_MB)
    )
    return λ_∂MB∂H
end

function VJP_λ_∂MB∂H(VJPMode::DiscreteVJP, λ, H, simulation::Simulation, glacier, t)
    cache = simulation.cache
    step_MB = simulation.parameters.simulation.step_MB
    glacier.S .= glacier.B .+ H
    get_cumulative_climate!(glacier.climate, t, step_MB)

    mb_model = get_mb_model(
        simulation.model.mass_balance, simulation.cache.iceflow.glacier_idx)
    λ_∂MB∂H = if isa(mb_model, TImodel1)
        temp_bias = get_temp_bias(mb_model)
        downscale_2D_climate!(glacier; temp_bias = temp_bias)
        climate_2D_step = glacier.climate.climate_2D_step

        # Per-day Jacobian of PDD and snow wrt S (ΔS = S - ref_hgt), matching the daily
        # downscaling in downscale_2D_climate!. Both melt (PDD) and accumulation (snow)
        # depend on S through ΔS.
        climate = glacier.climate
        temp_vec = vec(climate.climate_raw_step.temp.data)
        prcp_vec = vec(climate.climate_raw_step.prcp.data)
        grad_vec = vec(climate.climate_raw_step.gradient.data)
        ΔS = climate_2D_step.elevation_diff
        ∂PDD∂S = zero(glacier.S)
        ∂snow∂S = zero(glacier.S)
        for d in eachindex(temp_vec)
            T_d, g_d, p_d = temp_vec[d] + temp_bias, grad_vec[d], prcp_vec[d]
            @. ∂PDD∂S += ifelse(T_d + g_d * ΔS > 0, g_d, 0.0)
            @. ∂snow∂S += ifelse((2 - T_d - g_d * ΔS > 0) & (2 - T_d - g_d * ΔS < 2),
                -p_d * g_d / 2, 0.0)
        end
        ∂MB∂S = (PRECIP_UNIT_CONVERSION * mb_model.prcp_fac .* ∂snow∂S .-
                 mb_model.DDF .* ∂PDD∂S) ./ (step_MB / (1 / 12))

        cache.iceflow.MB .= compute_MB(mb_model, glacier.climate.climate_2D_step, step_MB)
        MB = cache.iceflow.MB
        MB_mask = cache.iceflow.MB_mask

        # MB, MB_mask, MB_total = ifm.MB, ifm.MB_mask, ifm.MB_total
        MB_mask .= ((H .> 0.0) .&& (MB .< 0.0)) .|| ((H .> 10.0) .&& (MB .>= 0.0))
        # Set MB to zero outside of MB_mask
        MB[.!MB_mask] .= 0
        # Get the linear indices where MB_mask is true
        mask_indices = findall(MB_mask)
        # Among those, find where ice would disappear after MB application
        mask_ice_disappear = (H[mask_indices] .+ MB[mask_indices]) .< 0.0
        # Get the actual indices to modify
        disappear_indices = mask_indices[mask_ice_disappear]
        # Clip MB in-place at those indices
        MB[disappear_indices] .= .-H[disappear_indices]

        λ_∂MB∂H = zero(λ)
        λ_∂MB∂H[MB_mask] = (∂MB∂S .* λ)[MB_mask]
        λ_∂MB∂H[disappear_indices] .= -λ[disappear_indices]
        λ_∂MB∂H
    else
        throw("The discrete VJP for model $(typeof(mb_model)) is not supported yet.")
    end

    return λ_∂MB∂H
end

function VJP_λ_∂MB∂H(VJPMode::NoVJP, λ, H, simulation::Simulation, glacier, t)
    return zero(λ)
end

# Automatic (SciMLSensitivityAdjoint) differentiation of H → V. `V_from_H` calls
# `surface_V` / `surface_V_diffusivity!`, which hits an Enzyme LLVM verification issue
# (ODINN-SciML/Huginn.jl#190), and `V = ‖(Vx, Vy)‖` needs an analytical 0/0 guard at
# ice-free cells where Vx = Vy = V = 0. This custom Enzyme rule delegates to
# `Huginn.surface_V_inplace!` via `∂V_from_H_vjp!`, as `VJP_λ_∂SIA∂H(::EnzymeVJP, …)` does.

# Enzyme VJP of H → (Vx, Vy) through `Huginn.surface_V_inplace!`: returns (∂H, ∂θ) for the
# seeds (dVx, dVy), which already include the part of V = ‖(Vx, Vy)‖.
function ∂V_from_H_vjp!(dVx, dVy, H, θ, simulation, t)
    _Vx = zero(H)
    _Vy = zero(H)
    dH = Enzyme.make_zero(H)
    dθ = Enzyme.make_zero(θ)
    _sim = Enzyme.make_zero(simulation)
    # Runtime activity needed for deterministic compilation (matches SciML's EnzymeVJP).
    Enzyme.autodiff(
        EnzymeCore.set_runtime_activity(EnzymeCore.Reverse), Huginn.surface_V_inplace!, Const,
        Duplicated(_Vx, dVx),
        Duplicated(_Vy, dVy),
        Duplicated(H, dH),
        Duplicated(simulation, _sim),
        Const(t),
        Duplicated(θ, dθ)
    )
    return dH, dθ
end

function EnzymeCore.EnzymeRules.inactive_kwarg(
        ::typeof(Huginn.V_from_H), simulation::Inversion, H, t, θ; kwargs...)
    nothing
end

# Lets Enzyme (SciMLSensitivityAdjoint path) differentiate velocity-based losses.
# Only the `:centered` placement is supported: the Enzyme VJP differentiates
# `Huginn.surface_V_inplace!`, which has the `:centered` placement built in.
function EnzymeCore.EnzymeRules.augmented_primal(
        config::EnzymeCore.EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(Huginn.V_from_H)},
        ::Type{RTA},
        simulation::EnzymeCore.Annotation{<:Inversion},
        H::EnzymeCore.Annotation{<:Matrix{<:AbstractFloat}},
        t::EnzymeCore.Annotation{<:Real},
        θ::EnzymeCore.Annotation;
        padding_method = :centered
) where {RTA <: EnzymeCore.Annotation}
    padding_method == :centered ||
        throw(ArgumentError("Only the :centered padding_method is supported by the automatic adjoint, got $(padding_method)."))
    Vx, Vy,
    V = Huginn.V_from_H(
        simulation.val, H.val, t.val, θ.val; padding_method = padding_method)
    primal = EnzymeCore.EnzymeRules.needs_primal(config) ? (Vx, Vy, V) : nothing
    shadow = if EnzymeCore.EnzymeRules.needs_shadow(config)
        (Enzyme.make_zero(Vx), Enzyme.make_zero(Vy), Enzyme.make_zero(V))
    else
        nothing
    end
    tape = EnzymeCore.EnzymeRules.needs_shadow(config) ?
           (shadow, Vx, Vy, V, copy(H.val)) : nothing
    return EnzymeCore.EnzymeRules.AugmentedReturn(primal, shadow, tape)
end

const _DEFERRED_V_VJP_KEY = :_ODINN_DEFERRED_V_VJPS

function _apply_or_defer_V_from_H_vjp!(
        dVx, dVy, H_saved, θ_val, sim_val, t_val, H_dval, θ_dval)
    queue = get(task_local_storage(), _DEFERRED_V_VJP_KEY, nothing)
    if !isnothing(queue)
        push!(queue, (dVx, dVy, H_saved, θ_val, sim_val, t_val, H_dval, θ_dval))
        return nothing
    end
    # Standalone Enzyme call outside `grad_parallel_loss_iceflow!`: use `Base.invokelatest`
    # so the nested `Enzyme.autodiff` compiles in its own LLVM module.
    ∂H, ∂θ = Base.invokelatest(∂V_from_H_vjp!, dVx, dVy, H_saved, θ_val, sim_val, t_val)
    !isnothing(H_dval) && (H_dval .+= ∂H)
    !isnothing(θ_dval) && (θ_dval .+= ∂θ)
    return nothing
end

function _flush_deferred_V_from_H_vjps!(queue)
    for (dVx, dVy, H_saved, θ_val, sim_val, t_val, H_dval, θ_dval) in queue
        ∂H, ∂θ = ∂V_from_H_vjp!(dVx, dVy, H_saved, θ_val, sim_val, t_val)
        !isnothing(H_dval) && (H_dval .+= ∂H)
        !isnothing(θ_dval) && (θ_dval .+= ∂θ)
    end
    empty!(queue)
    return nothing
end

function _extract_shadow(arg, rta::Bool)
    if arg isa Duplicated || arg isa DuplicatedNoNeed
        return (rta && arg.dval === arg.val) ? nothing : arg.dval
    elseif arg isa MixedDuplicated
        return (rta && arg.dval[] === arg.val) ? nothing : arg.dval[]
    end
    return nothing
end

function EnzymeCore.EnzymeRules.reverse(
        config::EnzymeCore.EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(Huginn.V_from_H)},
        ::Type{RTA},
        tape,
        simulation::EnzymeCore.Annotation{<:Inversion},
        H::EnzymeCore.Annotation{<:Matrix{<:AbstractFloat}},
        t::EnzymeCore.Annotation{<:Real},
        θ::EnzymeCore.Annotation;
        padding_method = :centered
) where {RTA <: EnzymeCore.Annotation}
    if EnzymeCore.EnzymeRules.needs_shadow(config)
        (dVx_out, dVy_out, dV_out), Vx, Vy, V, H_saved = tape
        # Fold all three output cotangents into (dVx, dVy) seeds for Enzyme.
        # ΔV through V = ‖(Vx, Vy)‖ is handled analytically here to avoid 0/0 NaN
        # at ice-free cells where Vx = Vy = V = 0.
        dVx = copy(dVx_out)
        dVy = copy(dVy_out)
        @. dVx += ifelse(V > 0, dV_out * Vx / V, zero(eltype(Vx)))
        @. dVy += ifelse(V > 0, dV_out * Vy / V, zero(eltype(Vy)))
        Enzyme.make_zero!(dVx_out)
        Enzyme.make_zero!(dVy_out)
        Enzyme.make_zero!(dV_out)

        rta = EnzymeCore.EnzymeRules.runtime_activity(config)
        H_dval = _extract_shadow(H, rta)
        θ_dval = _extract_shadow(θ, rta)
        if (!isnothing(H_dval) || !isnothing(θ_dval)) &&
           (any(!iszero, dVx) || any(!iszero, dVy))
            _apply_or_defer_V_from_H_vjp!(
                dVx, dVy, H_saved, θ.val, simulation.val, t.val, H_dval, θ_dval)
        end
    end
    return (
        simulation isa Active ? zero(simulation.val) : nothing,
        H isa Active ? zero(H.val) : nothing,
        t isa Active ? zero(t.val) : nothing,
        θ isa Active ? zero(θ.val) : nothing
    )
end

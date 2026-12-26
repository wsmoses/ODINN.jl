import Sleipnir: prepare_vjp_law, ∂law∂θ!, ∂law∂inp!

"""
    struct VJPsPrepLaw <: AbstractPrepVJP

A container struct that holds all objects needed to compute vector-Jacobian
products (VJPs) for a law using DifferentiationInterface.

Fields:

  - `prep_θ`: Precomputed gradient preparation for parameters θ.
  - `prep_inp`: Precomputed gradient preparation for inputs.
  - `law`: Law being differentiated.
  - `law_cache`: Mutable cache passed to the law via `DI.Cache`.

This struct is used to prepare the VJP computation with DifferentiationInterface (DI).
Depending on the AD backend, DI might require to precompile code and this struct stores the results.
This allows each VJP call to be fast in the adjoint PDE by reusing the preparation results.
"""
mutable struct VJPsPrepLaw <: AbstractPrepVJP
    prep_θ::Any
    prep_inp::Any
    law::Any
    law_cache::Any
end

_eval_law_θ_first(θ, inp, law, law_cache) = law.f.f(law_cache, inp, θ)
_eval_law_inp_first(inp, θ, law, law_cache) = law.f.f(law_cache, inp, θ)

function prepare_vjp_law(
        simulation::Inversion,
        law::Union{
            Law{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                <:Sleipnir.GenInputsAndApply{<:Any, <:Function}, CustomVJP},
            Law{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Function, CustomVJP}},
        law_cache,
        θ,
        glacier_idx
)
    nothing
end
function prepare_vjp_law(
        simulation::Inversion,
        law::Union{
            Law{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, DIVJP},
            Law{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                <:Sleipnir.GenInputsAndApply{<:Any, DIVJP}, <:Any}
        },
        law_cache,
        θ,
        glacier_idx
)
    # Don't prepare the VJPs with DI if it's not necessary
    if isa(simulation.parameters.UDE.grad, SciMLSensitivityAdjoint) ||
       isa(simulation.parameters.UDE.grad, DummyAdjoint)
        return nothing
    end
    if isa(simulation.parameters.UDE.grad.VJP_method, EnzymeVJP)
        return nothing
    end

    # Initialize inputs with zeros
    values_inputs = map(law.f.inputs) do input
        zero(input, simulation, glacier_idx)
    end

    # Transform inputs to scalar inputs
    packed_inputs = map(values_inputs) do val
        only(similar(val, ()))
    end

    backend = simulation.parameters.UDE.grad.VJP_method.regressorADBackend
    prep_θ = DI.prepare_gradient(
        _eval_law_θ_first, backend, θ,
        DI.Constant(packed_inputs), DI.Constant(law), DI.Cache(law_cache))
    prep_inp = DI.prepare_gradient(
        _eval_law_inp_first, backend, packed_inputs,
        DI.Constant(θ), DI.Constant(law), DI.Cache(law_cache))
    return VJPsPrepLaw(prep_θ, prep_inp, law, law_cache)
end

function ∂law∂inp!(vjpsPrepLaw::AbstractPrepVJP, backend::DI.AbstractADType, inp, θ)
    tmp = DI.gradient(
        _eval_law_inp_first, vjpsPrepLaw.prep_inp, backend, inp,
        DI.Constant(θ), DI.Constant(vjpsPrepLaw.law), DI.Cache(vjpsPrepLaw.law_cache))
    values(tmp)
end
function ∂law∂θ!(vjpsPrepLaw::AbstractPrepVJP, backend::DI.AbstractADType, inp, θ)
    DI.gradient(
        _eval_law_θ_first, vjpsPrepLaw.prep_θ, backend, θ,
        DI.Constant(inp), DI.Constant(vjpsPrepLaw.law), DI.Cache(vjpsPrepLaw.law_cache))
end

function ∂law∂inp!(
        law::Law{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, CustomVJP},
        law_cache, vjpsPrepLaw, backend, inp, θ)
    law.f_VJP_input.f(law_cache, inp, θ)
end
function ∂law∂inp!(
        law::Law{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, DIVJP},
        law_cache, vjpsPrepLaw::AbstractPrepVJP, backend, inp, θ)
    law_cache.vjp_inp .= ∂law∂inp!(vjpsPrepLaw, backend, inp, θ)
end

function ∂law∂θ!(
        law::Law{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, CustomVJP},
        law_cache, vjpsPrepLaw, backend, inp, θ)
    law.f_VJP_θ.f(law_cache, inp, θ)
end
function ∂law∂θ!(law::Law{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, DIVJP},
        law_cache, vjpsPrepLaw::AbstractPrepVJP, backend, inp, θ)
    law_cache.vjp_θ .= ∂law∂θ!(vjpsPrepLaw, backend, inp, θ)
end

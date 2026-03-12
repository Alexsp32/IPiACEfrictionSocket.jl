module IPiACEfrictionSocket

export ACEfrictionCalculator, run_driver

using AtomsBase
using AtomsCalculators
using ACEfriction
using ACEfriction.FrictionModels
using IPICalculator
using Sockets
using StaticArrays
using Unitful
using UnitfulAtomic
import JSON
import JuLIP
using Dates

# =============================================================================
# Units/types (match IPICalculator)
# =============================================================================
const bohr    = Unitful.ContextUnits(u"bohr", u"Å")
const hartree = Unitful.ContextUnits(u"hartree", u"eV")

const energy_type   = typeof(zero(Float64) * hartree)
const force_el_type = typeof(zero(SVector{3, Float64}) * (hartree / bohr))
const virial_type   = typeof(zero(SMatrix{3, 3, Float64}) * hartree)

const AU_TIME_PS = 2.4188843265864e-5 # 1 atomic time unit in picoseconds  #CODATA
const AMU_TO_AU = 1822.8885
# Assume ACE Sigma is mass-weighted and reported in sqrt(1/ps).
# Convert to i-PI atomic units before sending:
# - row/pairwise modes: scale rows by sqrt(mass_au)
# - column mode: scale columns by sqrt(mass_au)
const SIGMA_TO_AU_FACTOR = sqrt(AU_TIME_PS)

function mass_to_au(m)
    try
        return Float64(ustrip(u"u", uconvert(u"u", m))) * AMU_TO_AU
    catch
        return Float64(m) * AMU_TO_AU
    end
end

function sigma_dof_mass_scale(masses; friction_atoms::Union{Nothing,Vector{Int}}=nothing)
    m_au = [mass_to_au(mi) for mi in masses]
    sm = sqrt.(m_au)
    if !isnothing(friction_atoms)
        sm = sm[friction_atoms]
    end
    return vcat([fill(smi, 3) for smi in sm]...)
end

# =============================================================================
# Logging helpers
# =============================================================================

"""
logmsg("text"; level=:info, debug=true)

Writes to stderr with timestamp and flushes immediately.
"""
function logmsg(msg::AbstractString; level::Symbol=:info, debug::Bool=true)
    debug || return nothing
    ts = Dates.format(Dates.now(), "yyyy-mm-ddTHH:MM:SS.sss")
    print(stderr, "[$ts][$level] ", msg, "\n")
    flush(stderr)
    return nothing
end

"""
timeit(f) -> (val, seconds)
"""
function timeit(f::Function)
    t0 = time()
    v = f()
    return v, time() - t0
end

# =============================================================================
# Calculator wrapper
# =============================================================================

struct ACEfrictionCalculator
    friction_model::ACEfriction.MatrixModels.FrictionModel
    friction_evaluator_function::Function   # typically Sigma or Gamma
end

AtomsCalculators.@generate_interface function AtomsCalculators.potential_energy(
    system::AbstractSystem,
    calculator::ACEfrictionCalculator,
)
    return zero(energy_type)
end

AtomsCalculators.@generate_interface function AtomsCalculators.forces(
    system::AbstractSystem,
    calculator::ACEfrictionCalculator,
)
    return zeros(force_el_type, length(system))
end

AtomsCalculators.@generate_interface function AtomsCalculators.virial(
    system::AbstractSystem,
    calculator::ACEfrictionCalculator,
)
    return zero(virial_type)
end

# =============================================================================
# Helpers: build dense (3N×3N) from block matrices
# =============================================================================

"""
Build a dense block matrix, either for the full system or for a selected subset.
Assumes `model_inference[i,j]` returns a 3×3 block.
"""
function block_matrix_compact(model_inference; indices::Union{Nothing,AbstractVector{<:Integer}}=nothing)
    n_partial = size(model_inference, 1)
    if size(model_inference, 2) != n_partial
        error("model_inference must be square in atom blocks; got size $(size(model_inference))")
    end

    if indices === nothing
        source_indices = collect(1:n_partial)
        n_out = n_partial
    else
        full_indices = collect(indices)
        if length(full_indices) == n_partial
            source_indices = collect(1:n_partial)
            n_out = n_partial
        elseif maximum(full_indices) <= n_partial
            source_indices = full_indices
            n_out = length(full_indices)
        else
            error("indices length $(length(full_indices)) incompatible with partial block size $n_partial")
        end
    end

    out = zeros(Float64, 3n_out, 3n_out)
    out_blocks = [(1 + (k - 1) * 3):(k * 3) for k in 1:n_out]

    for (bi, i) in enumerate(source_indices), (bj, j) in enumerate(source_indices)
        blk = model_inference[i, j]
        if blk isa AbstractVector
            # Vector-valued block (e.g. cov): map to 3x3 with unit-norm column pattern
            # so that M*M' reproduces vector outer products.
            if length(blk) != 3
                error("Vector block has length $(length(blk)); expected 3")
            end
            v = reshape(Float64.(collect(blk)), 3, 1)
            @views out[out_blocks[bi], out_blocks[bj]] .= (v * ones(1, 3)) / sqrt(3.0)
        else
            @views out[out_blocks[bi], out_blocks[bj]] .= blk
        end
    end

    return out
end

function assert_finite_matrix(M::AbstractMatrix{<:Real}; name::AbstractString="matrix")
    if any(!isfinite, M)
        for i in eachindex(M)
            if !isfinite(M[i])
                error("$name contains non-finite value at linear index $i: $(M[i])")
            end
        end
        error("$name contains non-finite values")
    end
    return nothing
end

# =============================================================================
# Convert AtomsBase system -> JuLIP.Atoms
# =============================================================================

function system_to_julip(system::AbstractSystem)
    r = position(system, :)
    R = [SVector{3,Float64}(ustrip.(u"Å", uconvert.(u"Å", ri))) for ri in r]

    Z = JuLIP.AtomicNumber.(atomic_number(system, :))
    @assert length(R) == length(Z) "Mismatch building JuLIP atoms: |R| != |Z|"

    cv = cell_vectors(system)
    Hm = hcat([SVector{3,Float64}(ustrip.(u"Å", uconvert.(u"Å", v))) for v in cv]...)
    # Handle both cell-vector conventions seen in practice:
    # - extxyz/AtomsIO style: rows are lattice vectors -> transpose needed.
    # - i-PI POSDATA/FastSystem style: columns are lattice vectors -> no transpose.
    # Detect by checking skew placement in upper/lower triangle for typical triclinic cells.
    tol = 1e-12
    colwise_like = (abs(Hm[1,2]) < tol && abs(Hm[2,1]) > tol)
    H  = colwise_like ? SMatrix{3,3,Float64,9}(Hm) : SMatrix{3,3,Float64,9}(transpose(Hm))

    p = periodicity(system)
    P = SVector{3,Bool}(p...)

    dof = JuLIP.DofManager(length(R))
    V = fill(SVector{3,Float64}(0.0, 0.0, 0.0), length(R))
    m = fill(1.0, length(R))
    calc = nothing
    data = Dict{Any, JuLIP.JData{Float64}}()

    return JuLIP.Atoms(R, V, m, Z, H, P, calc, dof, data)
end

# =============================================================================
# Friction evaluation + JSON packing
# =============================================================================

function eval_friction(system::AbstractSystem, calculator::ACEfrictionCalculator; friction_atoms::Union{Nothing,Vector{Int}}=nothing)
    at = system_to_julip(system)
    if isnothing(friction_atoms)
        return Base.invokelatest(calculator.friction_evaluator_function,
                                 calculator.friction_model,
                                 at)
    end
    friction_set = Set(friction_atoms)
    return Base.invokelatest(calculator.friction_evaluator_function,
                             calculator.friction_model,
                             at;
                             filter=(i, _at) -> (i in friction_set))
end

function infer_sigma_mode(friction_model)::String
    if !hasproperty(friction_model, :matrixmodels)
        return "row"
    end
    modes = [occursin("PWCMatrixModel", string(typeof(mo))) for mo in values(friction_model.matrixmodels)]
    return all(modes) ? "pairwise" : "row"
end

function sigma_to_json(F::NamedTuple; friction_atoms::Union{Nothing,Vector{Int}}=nothing, sigma_factor::Float64=1.0, sigma_row_scale::Union{Nothing,Vector{Float64}}=nothing, sigma_col_scale::Union{Nothing,Vector{Float64}}=nothing, sigma_mode::String="row", debug::Bool=false, check_finite::Bool=false)
    sigma_dict = Dict{String, Any}()

    for rep_type in keys(F)
        rep_vector = getfield(F, rep_type)
        rep_vector_dict = Dict{String, Any}()

        for idx in eachindex(rep_vector)
            M = block_matrix_compact(rep_vector[idx]; indices=friction_atoms) .* sigma_factor
            if sigma_row_scale !== nothing
                @assert size(M, 1) == length(sigma_row_scale) "sigma row scale length mismatch: size(M,1)=$(size(M,1)) vs $(length(sigma_row_scale))"
                M = reshape(sigma_row_scale, :, 1) .* M
            end
            if sigma_col_scale !== nothing
                @assert size(M, 2) == length(sigma_col_scale) "sigma column scale length mismatch: size(M,2)=$(size(M,2)) vs $(length(sigma_col_scale))"
                M = M .* reshape(sigma_col_scale, 1, :)
            end
            check_finite && assert_finite_matrix(M; name="sigma[$rep_type][$idx]")
            # Julia JSON serializes Matrix in column-major nested arrays; emit row-major explicitly.
            rep_vector_dict[string(idx)] = [collect(@view M[i, :]) for i in 1:size(M, 1)]
        end

        sigma_dict[string(rep_type)] = rep_vector_dict
    end

    rep_order = [string(k) for k in keys(F)]
    sigma_meta = Dict{String, Any}(
        "rep_order" => rep_order,
        "sigma_mode" => sigma_mode,
    )
    if !isnothing(friction_atoms)
        sigma_meta["friction_atoms"] = [i - 1 for i in friction_atoms]
    end
    json = JSON.json(
        Dict{String, Any}(
            "sigma" => sigma_dict,
            "sigma_meta" => sigma_meta,
        )
    )
    logmsg("Packed sigma JSON chars=$(lastindex(json))"; level=:debug, debug=debug)
    return json
end

function gamma_to_json(F::AbstractMatrix; friction_atoms::Union{Nothing,Vector{Int}}=nothing, debug::Bool=false, check_finite::Bool=false)
    M = block_matrix_compact(F; indices=friction_atoms)
    check_finite && assert_finite_matrix(M; name="gamma")
    json = JSON.json(
        Dict{String, Any}(
            # Emit row-major explicitly for Python-side parsing consistency.
            "friction" => [collect(@view M[i, :]) for i in 1:size(M, 1)],
        )
    )
    logmsg("Packed gamma JSON chars=$(lastindex(json))"; level=:debug, debug=debug)
    return json
end

"""
Return (kind, json_string) where kind is :sigma or :friction
"""
function friction_to_json(F; friction_atoms::Union{Nothing,Vector{Int}}=nothing, sigma_factor::Float64=1.0, sigma_row_scale::Union{Nothing,Vector{Float64}}=nothing, sigma_col_scale::Union{Nothing,Vector{Float64}}=nothing, sigma_mode::String="row", debug::Bool=false, check_finite::Bool=false)
    if F isa NamedTuple
        return :sigma, sigma_to_json(F; friction_atoms=friction_atoms, sigma_factor=sigma_factor, sigma_row_scale=sigma_row_scale, sigma_col_scale=sigma_col_scale, sigma_mode=sigma_mode, debug=debug, check_finite=check_finite)
    elseif F isa AbstractMatrix
        return :friction, gamma_to_json(F; friction_atoms=friction_atoms, debug=debug, check_finite=check_finite)
    else
        error("Unknown friction output type: $(typeof(F))")
    end
end

# =============================================================================
# Sendforce (safer than reinterpret with Unitful/SVector)
# =============================================================================

"""
Send i-PI force packet + extras.

- forces: Vector length natoms, each is 3-vector with units Eh/bohr
- virial: 3×3 with units Eh
- extras_block: i-PI key/value block (NOT raw JSON by itself)
"""
function sendforce(comm, e::Number, forces::AbstractVector, virial::AbstractMatrix, extras_block::AbstractString;
                   debug::Bool=false)

    nat = length(forces)

    f_flat = Vector{Float64}(undef, 3*nat)
    @inbounds for i in 1:nat
        fi = forces[i]
        f_flat[3i-2] = (Float64 ∘ ustrip)(u"hartree/bohr", fi[1])
        f_flat[3i-1] = (Float64 ∘ ustrip)(u"hartree/bohr", fi[2])
        f_flat[3i-0] = (Float64 ∘ ustrip)(u"hartree/bohr", fi[3])
    end

    IPICalculator.sendmsg(comm, "FORCEREADY")

    write(comm, (Float64 ∘ ustrip)(u"hartree", e))
    write(comm, Int32(nat))
    write(comm, f_flat)

    v_flat = vec((Float64 ∘ ustrip).(u"hartree", virial))
    write(comm, v_flat)

    extras_bytes = Vector{UInt8}(codeunits(extras_block))
    write(comm, Int32(length(extras_bytes)))
    write(comm, extras_bytes)

    flush(comm)

    logmsg("Sent FORCEREADY natoms=$nat fbytes=$(8length(f_flat)) extras_bytes=$(length(extras_bytes))"; level=:debug, debug=debug)
    return nothing
end

# =============================================================================
# i-PI driver loop
# =============================================================================

function run_driver(
    init_structure,
    calc::ACEfrictionCalculator;
    friction_atoms::Vector{Int} = Int[],
    address = ip"127.0.0.1",
    port::Int = 31415,
    unixsocket = nothing,
    basename::String = "/tmp/ipi_",
    ignore_virial::Bool = false,

    # --- debug knobs ---
    debug::Bool = true,
    debug_headers::Bool = true,
    debug_every::Int = 1,
    validate_json::Bool = true,
    check_finite::Bool = false,
    max_extras_chars::Int = 50_000_000
)
    comm = isnothing(unixsocket) ? connect(address, port) : connect(basename * unixsocket)
    conn_kind = isnothing(unixsocket) ? "TCP" : "UNIX"
    logmsg("Connected to i-PI via " * conn_kind; debug=debug)
    sigma_mode = infer_sigma_mode(calc.friction_model)
    sigma_factor = SIGMA_TO_AU_FACTOR
    logmsg("Sigma packing mode: " * sigma_mode; debug=debug)
    logmsg("Sigma conversion factor to atomic units: " * string(sigma_factor); debug=debug)

    has_init = true
    has_data = false
    data = nothing

    masses = mass(init_structure, :)
    # from init_structure
    pbc = periodicity(init_structure)
    atom_species = species(init_structure, :)
    natoms_total = length(atom_species)
    active_friction_atoms = isempty(friction_atoms) ? nothing : friction_atoms
    sigma_mass_sc = sigma_dof_mass_scale(masses; friction_atoms=active_friction_atoms)
    sigma_row_sc = (sigma_mode == "row" || sigma_mode == "pairwise") ? sigma_mass_sc : nothing
    sigma_col_sc = (sigma_mode == "column") ? sigma_mass_sc : nothing

    istep = 0
    last_header = ""

    while true
        header = IPICalculator.recvmsg(comm)
        debug_headers && logmsg("recv header='$header' (prev='$last_header') has_data=$has_data"; level=:debug, debug=debug)
        last_header = header

        if header == "STATUS"
            if !has_init
                IPICalculator.sendmsg(comm, "NEEDINIT")
                logmsg("-> NEEDINIT"; level=:debug, debug=debug)
            elseif has_data
                IPICalculator.sendmsg(comm, "HAVEDATA")
                logmsg("-> HAVEDATA"; level=:debug, debug=debug)
            else
                IPICalculator.sendmsg(comm, "READY")
                logmsg("-> READY"; level=:debug, debug=debug)
            end

        elseif header == "INIT"
            _ = IPICalculator.recvinit(comm)
            has_init = true
            has_data = false
            logmsg("Received INIT"; debug=debug)

        elseif header == "POSDATA"
            istep += 1
            step_debug = debug && (debug_every > 0) && (istep % debug_every == 0)

            try
                pos, t_recv = timeit(() -> IPICalculator.recvposdata(comm))
                positions = pos[:positions]
                box = pos[:cell]
                try
                    cellA = [(
                        ustrip(u"Å", uconvert(u"Å", box[1][1])),
                        ustrip(u"Å", uconvert(u"Å", box[1][2])),
                        ustrip(u"Å", uconvert(u"Å", box[1][3])),
                    ), (
                        ustrip(u"Å", uconvert(u"Å", box[2][1])),
                        ustrip(u"Å", uconvert(u"Å", box[2][2])),
                        ustrip(u"Å", uconvert(u"Å", box[2][3])),
                    ), (
                        ustrip(u"Å", uconvert(u"Å", box[3][1])),
                        ustrip(u"Å", uconvert(u"Å", box[3][2])),
                        ustrip(u"Å", uconvert(u"Å", box[3][3])),
                    )]
                    step_debug && logmsg("POSDATA cell_A=$(cellA)"; debug=debug)
                catch
                end

                nat = length(positions)
                step_debug && logmsg("POSDATA step=$istep natoms=$nat"; debug=debug)

                @assert length(atom_species) == nat "POSDATA natoms ($nat) != init species ($(length(atom_species)))."
                system = FastSystem(box, pbc, positions, atom_species, masses)

                efv, t_efv = timeit() do
                    if ignore_virial
                        tmp = AtomsCalculators.energy_forces(system, calc)
                        (tmp..., virial=zero(virial_type))
                    else
                        AtomsCalculators.energy_forces_virial(system, calc)
                    end
                end

                fr, t_fr = timeit(() -> eval_friction(system, calc; friction_atoms=active_friction_atoms))

                if step_debug
                    logmsg("eval_friction typeof(fr)=$(typeof(fr))"; debug=debug)
                    if fr isa NamedTuple
                        if hasproperty(fr, :equ)
                            logmsg("fr.equ length=$(length(fr.equ)) size(fr.equ[1])=$(size(fr.equ[1]))"; debug=debug)
                        end
                        if hasproperty(fr, :inv)
                            logmsg("fr.inv length=$(length(fr.inv)) size(fr.inv[1])=$(size(fr.inv[1]))"; debug=debug)
                        end
                    elseif fr isa AbstractMatrix
                        logmsg("fr matrix size=$(size(fr))"; debug=debug)
                    end
                end

                kind_json, t_json = timeit(() -> friction_to_json(fr; friction_atoms=active_friction_atoms, sigma_factor=sigma_factor, sigma_row_scale=sigma_row_sc, sigma_col_scale=sigma_col_sc, sigma_mode=sigma_mode, debug=step_debug, check_finite=check_finite))
                kind, extras_json = kind_json

                if fr isa NamedTuple
                    try
                        mats = Matrix{Float64}[]
                        for rep_type in keys(fr)
                            rep_vector = getfield(fr, rep_type)
                            for idx in eachindex(rep_vector)
                                M = block_matrix_compact(rep_vector[idx]; indices=active_friction_atoms) .* sigma_factor
                                if sigma_row_sc !== nothing
                                    M = reshape(sigma_row_sc, :, 1) .* M
                                end
                                if sigma_col_sc !== nothing
                                    M = M .* reshape(sigma_col_sc, 1, :)
                                end
                                push!(mats, M)
                            end
                        end
                        if !isempty(mats)
                            nd = size(mats[1], 2)
                            gsent = zeros(Float64, nd, nd)
                            for M in mats
                                gsent .+= M * transpose(M)
                            end
                            d = diag(gsent)
                            open("ace_sent_gamma_diag.log", "a") do io
                                println(io, string(istep - 1) * " " * join(d, ","))
                            end
                            step_debug && logmsg("SENT_GAMMA_DIAG_AU=$(d)"; debug=debug)
                        end
                    catch
                    end
                end

                if lastindex(extras_json) > max_extras_chars
                    error("extras_json too large: chars=$(lastindex(extras_json)) > max_extras_chars=$max_extras_chars")
                end

                if validate_json
                    JSON.parse(extras_json)  # throws if invalid
                    step_debug && logmsg("JSON validated OK"; debug=debug)
                end

                # ---------------------------
                # FIX: wrap as i-PI key/value extras block
                # ---------------------------
                #extras_block = make_ipi_extras_block(kind, extras_json)
                #step_debug && logmsg("Extras block prefix='$(first(extras_block, min(12,lastindex(extras_block))))'"; level=:debug, debug=debug)

                data = (efv..., extras=extras_json)
                has_data = true

                step_debug && logmsg(
                    "POSDATA timings: recv=$(round(t_recv, digits=4))s efv=$(round(t_efv,digits=4))s fric=$(round(t_fr,digits=4))s json=$(round(t_json,digits=4))s";
                    level=:debug, debug=debug
                )

            catch err
                logmsg("ERROR during POSDATA step=$istep: $(err)"; level=:error, debug=true)
                showerror(stderr, err, catch_backtrace())
                print(stderr, "\n"); flush(stderr)
                rethrow()
            end

        elseif header == "GETFORCE"
            if !has_data
                logmsg("GETFORCE received but no data available (missing POSDATA?)"; level=:error, debug=true)
                error("Protocol error: GETFORCE without prior POSDATA")
            end

            try
                step_debug = debug && (debug_every > 0) && (istep % debug_every == 0)
                _, t_send = timeit(() -> sendforce(comm, data[:energy], data[:forces], data[:virial], data[:extras]; debug=step_debug))
                has_data = false
                step_debug && logmsg("GETFORCE send time=$(round(t_send,digits=4))s"; level=:debug, debug=debug)
            catch err
                logmsg("ERROR during GETFORCE step=$istep: $(err)"; level=:error, debug=true)
                showerror(stderr, err, catch_backtrace())
                print(stderr, "\n"); flush(stderr)
                rethrow()
            end

        elseif header == "EXIT"
            logmsg("Server sent EXIT - closing connection"; debug=true)
            close(comm)
            break

        else
            logmsg("Unknown header '$header' - closing"; level=:error, debug=true)
            close(comm)
            error("Message not recognised: $header")
        end
    end

    return nothing
end

end # module

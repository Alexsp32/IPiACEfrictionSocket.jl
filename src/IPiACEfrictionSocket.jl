module IPiACEfrictionSocket

export ACEfrictionCalculator, run_driver

using AtomsCalculators,ACEfriction,IPICalculator, AtomsBase
using ACEfriction.FrictionModels
using Unitful, UnitfulAtomic
import JSON
import JuLIP
using Sockets
using ArgParse

# Reusing interface definitions from AtomsCalculators.jl

struct ACEfrictionCalculator 
    friction_model::ACEfriction.MatrixModels.FrictionModel
    friction_evaluator_function::Function
end

# Return zero energy, forces and virials based on the AtomsCalculators.jl interface spec
AtomsCalculators.@generate_interface function AtomsCalculators.potential_energy(
    system::AbstractSystem, 
    calculator::ACEfrictionCalculator,
)
    return 0.0u"hartree"
end

AtomsCalculators.@generate_interface function AtomsCalculators.forces(
    system::AbstractSystem, 
    calculator::ACEfrictionCalculator,
)
    return zeros(3, length(system))
end

AtomsCalculators.@generate_interface function AtomsCalculators.virial(
    system::AbstractSystem, 
    calculator::ACEfrictionCalculator,
)
    return zeros(3, 3)
end

# Slicing function to build matrices out of the returned block matrices
function block_matrix_slice(model_inference; indices = [1,2])
    final_eft = zeros(Float64, 3*length(indices),3*length(indices)) # Size of input EFT
    
    # Generate 3x3 sub-blocks for each friction index
    eft_index_blocks = [(1+(idx-1)*3):(3*idx) for idx in 1:length(indices)]
    index_combo = Iterators.product(indices, indices)
    friction_blocks = Iterators.product(eft_index_blocks, eft_index_blocks)
    
    for (block,idx) in zip(friction_blocks, index_combo)
        @views final_eft[block...] .= model_inference[idx...]
    end
    
    return final_eft
end

# Evaluate friction and process it into a JSON dictionary
function friction(
    system::AbstractSystem, 
    calculator::ACEfrictionCalculator,
)
    julip_atoms = JuLIP.Atoms(system)
    friction_result = calculator.friction_evaluator_function(calculator.friction_model, julip_atoms)
    return friction_to_json(friction_result)
end

function friction_to_json(F::NamedTuple; friction_atoms::Vector{Int}=[1,2]) # This packs a Sigma result
    sigma_dict = Dict{String, Any}()
    for rep_type in keys(F) # Go through invariant, covariant and equivariant reps
        rep_vector_dict = Dict{String, Any}()
        rep_vector = getfield(F, rep_type)
        for idx in eachindex(rep_vector) # Go through each rep's noise process outputs
            # Each index is a matrix keyed with its position in the rep vector. 
            rep_vector_dict["$(idx)"] = block_matrix_slice(rep_vector[idx]; indices = friction_atoms)
        end
        sigma_dict[String(rep_type)] = rep_vector_dict
    end
    final_dict = Dict{String, Any}(
        "sigma" => sigma_dict,
    )
    return JSON.json(Dict{String, Any}("friction" => final_dict))
end

function friction_to_json(F::AbstractMatrix; friction_atoms::Vector{Int}=[1,2]) # This packs a Gamma result
    mass_weighting = repeat(sqrt.(austrip.(mass[friction_atoms])), inner = 3) * repeat(sqrt.(austrip.(mass[friction_atoms])), inner = 3)'
    EFT = block_matrix_slice(F; indices = friction_atoms) .* mass_weighting, # mass-weight friction tensor (this means we need to handle D mass properly)
    return JSON.json(Dict{String, Any}("friction" => EFT))
end

# Now need to modify IPICalculator.jl's run_driver to also supply friction and the format to place friction in.

"""
    run_driver(init_structure, calculator; address=ip"127.0.0.1", port=31415, unixsocket=nothing, basename="/tmp/ipi_" )

Connect i-PI driver to server at given `address` using `port` (default localhost and 31415).
If `unixsocket` is something, it will be used to connect to the server using Unix socket
at `basename*unixsocket`. If `unixsocket` is not given, the server will use network connection.

You need to give initial structure as i-PI protocol does not transfer atom symbols.
This means that, if you want to change the number of atoms or their symbols, you need
to lauch a new driver.

Calculator has major events logged at info level and all communication logged at debug level. 

You can use `ignore_virial=true` to ignore virial calculation. This is useful if your calculator does not
support virial calculation or when virial is not needed. In this case, the calculator will send zero virial to the server.

# Example
```julia
using IPIcalculator
using AtomsBase, AtomsCalculators

# Default for localhost and port 31415
run_driver(init_structure, calc)

# Custom port and address
run_driver(init_structure, calc; address="some.ip.address", port=12345)

# Custom Unix socket at /tmp/ipi_my_socket
run_driver(init_structure, calc; unixsocket="my_socket", basename="/tmp/ipi_")

# Calculation without virial (localhost and port 31415)
run_driver(init_structure, calc; ignore_virial=true)
```
"""
function run_driver(
        init_structure,
        calc::ACEfrictionCalculator;
        friction_atoms = [1,2],
        address=ip"127.0.0.1",
        port=31415,
        unixsocket=nothing,
        basename="/tmp/ipi_",
        ignore_virial=false,
    )
    if isnothing( unixsocket )
        comm = connect(address, port)
    else 
        comm = connect(basename * unixsocket)
    end
    has_init = true  # we have init structure as an input
    has_data = false
    data = nothing

    pbc = periodicity(init_structure)
    masses = mass(init_structure, :)
    atom_species = species(init_structure, :)
    positions = position(init_structure, :)
    box = cell_vectors(init_structure)


    while true
        header = IPICalculator.recvmsg(comm)

        if header == "STATUS"
            if !has_init
                IPICalculator.sendmsg(comm, "NEEDINIT")
            elseif has_data
                IPICalculator.sendmsg(comm, "HAVEDATA")
            else
                IPICalculator.sendmsg(comm, "READY")
            end
        elseif header == "INIT"
            init = IPICalculator.recvinit(comm)
            # we don't init anything for now
            has_init = true
            has_data = false
        elseif header == "POSDATA"
            pos = IPICalculator.recvposdata(comm)
            positions = pos[:positions]
            box = pos[:cell]
            @assert length(atom_species) == length(positions) "received amount of position data does no match the atomic symbol data"
            system = FastSystem(box, pbc, positions, atom_species, masses)
            if ignore_virial
                tmp = AtomsCalculators.energy_forces(system, calc)
                data = (tmp..., virial=zero(virial_type))
            else
                data = AtomsCalculators.energy_forces_virial(system, calc)
            end
            friction_result = friction(system, calc)
            # Process friction into the agreed JSON format
            data = (data..., friction=friction_to_json(friction_result; friction_atoms = friction_atoms))
            has_data = true
        elseif header == "GETFORCE"
            sendforce(comm, data[:energy], data[:forces], data[:virial], data[:friction])
            has_data = false
        elseif header == "EXIT"
            @info "Server send EXIT signal - closing connection" 
            close(comm)
            break
        else
            close(comm)
            error("Message not recognised")
        end
        
    end
    return nothing
end

function sendforce(comm, e::Number, forces::AbstractVector, virial::AbstractMatrix, friction)
    etype = (eltype ∘ eltype)(forces)
    f_tmp = reinterpret(reshape, etype, forces)
    IPICalculator.sendmsg(comm, "FORCEREADY")
    write(comm, (Float64 ∘ ustrip)(u"hartree", e) )
    write(comm, Int32( length(forces) ) )
    write(comm, (Float64 ∘ ustrip).(u"hartree/bohr", f_tmp) )
    write(comm, (Float64 ∘ ustrip).(u"hartree", virial) )

    write(comm, friction |> length |> Int32) # Indicate the length of the friction JSON string
    write(comm, friction) # Send the friction JSON string (which should be UTF8 encoded by design)

    # Send single byte at end to make sure we are alive ? Do I still need this if I send extras?
    write(comm, one(Int32) )
    write(comm, zero(UInt8) )
end

# And now an "app" to run everything directly from the command line
function (@main)(ARGS)
    xyz_path = ARGS[1]
    model_path = ARGS[2]
    friction_model = read_dict(load_dict(model_path))
    atoms = JuLIP.read_extxyz(xyz_path)
    system = AtomsBase.FlexibleSystem(atoms)
    run_driver(
        system, 
        ACEfrictionCalculator(friction_model, Sigma)
    )
end

end

module VLFSROM

using LinearAlgebra
using BlockArrays
using Plots
using Random
using Serialization
using SparseArrays

using Gridap
using Gridap.Algebra
using Gridap.Arrays
using Gridap.CellData
using Gridap.Geometry
using Gridap.FESpaces
using Gridap.Fields
using Gridap.Helpers
using Gridap.MultiField
using Gridap.ODEs
using Gridap.ReferenceFEs
using Gridap.TensorValues

using GridapDistributed
using PartitionedArrays

using GridapSolvers
using GridapSolvers.LinearSolvers
using GridapSolvers.NonlinearSolvers
using GridapSolvers.MultilevelTools
using GridapSolvers.BlockSolvers

using LowRankApprox

using GridapROMs
using GridapROMs.Utils
using GridapROMs.ParamDataStructures
using GridapROMs.ParamAlgebra
using GridapROMs.ParamFESpaces
using GridapROMs.ParamSteady
using GridapROMs.ParamODEs
using GridapROMs.RBSteady
using GridapROMs.RBTransient
using GridapROMs.Distributed

import DrWatson: save
import Gridap.Arrays: setsize!
import Gridap.Fields: LinearCombinationMap,BroadcastingFieldOpMap
import Gridap.Helpers: @abstractmethod
import Gridap.TensorValues: outer
import GridapDistributed: BlockPVector, change_ghost
import GridapROMs.Distributed: DistributedSnapshots,DistributedTransientSnapshots,GenericPArray,GenericPMatrix,LocalDofs,nzreduce,row_partition
import GridapROMs.ParamDataStructures: TrivialParamFunction,GenericTransientRealisation,get_realisation,get_sampling_style
import GridapROMs.RBSteady: get_state_reduction,get_residual_reduction,get_jacobian_reduction,num_offline_params,_getcols
import LowRankApprox: psvdrank
import GridapSolvers: init!,update!,finalize!
import GridapSolvers.LinearSolvers: GMRESSolver,GMRESNumericalSetup,FGMRESSolver,FGMRESNumericalSetup,krylov_cache_length,expand_krylov_caches!,krylov_residual!,krylov_mul!

include("GridapFixes.jl")

export to_time_domain
export periodic_initial_values
include("GridapROMsFixes.jl")

include("ComplexKrylov.jl")

export rom_study
export extend_snapshots
export plot_sol
export is_main
include("ROMStudies.jl")

end

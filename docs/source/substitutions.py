# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

# define substitutions for all important interface classes
interfaces = """

.. |BasicObject| replace:: :class:`~pymor.core.base.BasicObject`
.. |BlockVectorSpace| replace:: :class:`BlockVectorSpace <pymor.vectorarrays.block.BlockVectorSpace>`
.. |BoundaryInfos| replace:: :class:`BoundaryInfos <pymor.discretizers.builtin.grids.interfaces.BoundaryInfo>`
.. |BoundaryInfo| replace:: :class:`BoundaryInfo <pymor.discretizers.builtin.grids.interfaces.BoundaryInfo>`
.. |DomainDescriptions| replace:: :class:`DomainDescriptions <pymor.analyticalproblems.domaindescriptions.DomainDescription>`
.. |DomainDescription| replace:: :class:`DomainDescription <pymor.analyticalproblems.domaindescriptions.DomainDescription>`
.. |Functionals| replace:: :class:`Functionals <pymor.operators.interface.Operator>`
.. |Functional| replace:: :class:`Functional <pymor.operators.interface.Operator>`
.. |Functions| replace:: :class:`Functions <pymor.analyticalproblems.functions.Function>`
.. |Function| replace:: :class:`Function <pymor.analyticalproblems.functions.Function>`
.. |Grids| replace:: :class:`Grids <pymor.discretizers.builtin.grids.interfaces.Grid>`
.. |Grid| replace:: :class:`Grid <pymor.discretizers.builtin.grids.interfaces.Grid>`
.. |ImmutableObject| replace:: :class:`~pymor.core.base.ImmutableObject`
.. |Immutable| replace:: :class:`Immutable <pymor.core.base.ImmutableObject>`
.. |LincombOperators| replace:: :class:`LincombOperators <pymor.operators.constructions.LincombOperator>`
.. |LincombOperator| replace:: :class:`LincombOperator <pymor.operators.constructions.LincombOperator>`
.. |Models| replace:: :class:`Models <pymor.models.interface.Model>`
.. |Model| replace:: :class:`Model <pymor.models.interface.Model>`
.. |Operators| replace:: :class:`Operators <pymor.operators.interface.Operator>`
.. |Operator| replace:: :class:`Operator <pymor.operators.interface.Operator>`
.. |ReferenceElements| replace:: :class:`ReferenceElements <pymor.discretizers.builtin.grids.interfaces.ReferenceElement>`
.. |ReferenceElement| replace:: :class:`ReferenceElement <pymor.discretizers.builtin.grids.interfaces.ReferenceElement>`
.. |Regressors| replace:: :class:`regressors <pymor.algorithms.ml.base_regressor.BaseRegressor>`
.. |Regressor| replace:: :class:`regressor <pymor.algorithms.ml.base_regressor.BaseRegressor>`
.. |RemoteObjects| replace:: :class:`RemoteObjects <pymor.parallel.interface.RemoteObject>`
.. |RemoteObject| replace:: :class:`RemoteObject <pymor.parallel.interface.RemoteObject>`
.. |VectorArrays| replace:: :class:`VectorArrays <pymor.vectorarrays.interface.VectorArray>`
.. |VectorArray| replace:: :class:`VectorArray <pymor.vectorarrays.interface.VectorArray>`
.. |VectorSpaces| replace:: :class:`VectorSpaces <pymor.vectorarrays.interface.VectorSpace>`
.. |VectorSpace| replace:: :class:`VectorSpace <pymor.vectorarrays.interface.VectorSpace>`
.. |WorkerPools| replace:: :class:`WorkerPools <pymor.parallel.interface.WorkerPool>`
.. |WorkerPool| replace:: :class:`WorkerPool <pymor.parallel.interface.WorkerPool>`
.. |immutable| replace:: :class:`immutable <pymor.core.base.ImmutableObject>`

"""  # noqa: E501

# substitutions for the most important classes and methods in pyMOR
common = """
.. |AdjointOperators| replace:: :class:`AdjointOperators <pymor.operators.constructions.AdjointOperator>`
.. |AdjointOperator| replace:: :class:`~pymor.operators.constructions.AdjointOperator`
.. |Array| replace:: :class:`NumPy array <numpy.ndarray>`
.. |BarycentricRationalTransferFunctions| replace:: :class:`BarycentricRationalTransferFunctions <pymor.models.barycentric.BarycentricRationalTransferFunction>`
.. |BarycentricRationalTransferFunction| replace:: :class:`~pymor.models.barycentric.BarycentricRationalTransferFunction`
.. |BernoulliEquations| replace:: :class:`BernoulliEquations <pymor.solvers.matrix_equations.equations.BernoulliEquation>`
.. |BernoulliEquation| replace:: :class:`~pymor.solvers.matrix_equations.equations.BernoulliEquation`
.. |BernoulliSolver| replace:: :class:`~pymor.solvers.matrix_equations.interface.BernoulliSolver`
.. |BilinearTransformation| replace:: :class:`~pymor.models.transforms.BilinearTransformation`
.. |BitmapFunctions| replace:: :class:`BitmapFunctions <pymor.analyticalproblems.functions.BitmapFunction>`
.. |BitmapFunction| replace:: :class:`~pymor.analyticalproblems.functions.BitmapFunction`
.. |BlockColumnOperator| replace:: :class:`~pymor.operators.block.BlockColumnOperator`
.. |BlockOperators| replace:: :class:`BlockOperators <pymor.operators.block.BlockOperator>`
.. |BlockOperator| replace:: :class:`~pymor.operators.block.BlockOperator`
.. |BlockVectorArray| replace:: :class:`~pymor.vectorarrays.block.BlockVectorArray`
.. |CacheRegion| replace:: :class:`~pymor.core.cache.CacheRegion`
.. |CacheableObject| replace:: :class:`~pymor.core.cache.CacheableObject`
.. |CanonicalSymplecticFormOperator| replace:: :class:`~pymor.operators.symplectic.CanonicalSymplecticFormOperator`
.. |CayleyTransformation| replace:: :class:`~pymor.models.transforms.CayleyTransformation`
.. |CircleDomain| replace:: :class:`~pymor.analyticalproblems.domaindescriptions.CircleDomain`
.. |ConcatenationOperators| replace:: :class:`ConcatenationOperators <pymor.operators.constructions.ConcatenationOperator>`
.. |ConcatenationOperator| replace:: :class:`~pymor.operators.constructions.ConcatenationOperator`
.. |ConstantFunctions| replace:: :class:`ConstantFunctions <pymor.analyticalproblems.functions.ConstantFunction>`
.. |ConstantFunction| replace:: :class:`~pymor.analyticalproblems.functions.ConstantFunction`
.. |CylindricalDomain| replace:: :class:`~pymor.analyticalproblems.domaindescriptions.CylindricalDomain`
.. |EmpiricalInterpolatedOperators| replace:: :class:`EmpiricalInterpolatedOperators <pymor.operators.ei.EmpiricalInterpolatedOperator>`
.. |EmpiricalInterpolatedOperator| replace:: :class:`~pymor.operators.ei.EmpiricalInterpolatedOperator`
.. |ExpressionFunctions| replace:: :class:`ExpressionFunctions <pymor.analyticalproblems.functions.ExpressionFunction>`
.. |ExpressionFunction| replace:: :class:`~pymor.analyticalproblems.functions.ExpressionFunction`
.. |ExpressionParameterFunctionals| replace:: :class:`ExpressionParameterFunctionals <pymor.parameters.functionals.ExpressionParameterFunctional>`
.. |ExpressionParameterFunctional| replace:: :class:`~pymor.parameters.functionals.ExpressionParameterFunctional`
.. |IdentityOperator| replace:: :class:`~pymor.operators.constructions.IdentityOperator`
.. |InstationaryModel| replace:: :class:`~pymor.models.basic.InstationaryModel`
.. |InstationaryProblem| replace:: :class:`~pymor.analyticalproblems.instationary.InstationaryProblem`
.. |LTIModels| replace:: :class:`LTIModels <pymor.models.iosys.LTIModel>`
.. |LTIModel| replace:: :class:`~pymor.models.iosys.LTIModel`
.. |LincombFunctions| replace:: :class:`LincombFunctions <pymor.analyticalproblems.functions.LincombFunction>`
.. |LincombFunction| replace:: :class:`~pymor.analyticalproblems.functions.LincombFunction`
.. |LineDomain| replace:: :class:`~pymor.analyticalproblems.domaindescriptions.LineDomain`
.. |LinearDelayModels| replace:: :class:`LinearDelayModels <pymor.models.iosys.LinearDelayModel>`
.. |LinearDelayModel| replace:: :class:`~pymor.models.iosys.LinearDelayModel`
.. |ListVectorArrays| replace:: :class:`ListVectorArrays <pymor.vectorarrays.list.ListVectorArray>`
.. |ListVectorArray| replace:: :class:`~pymor.vectorarrays.list.ListVectorArray`
.. |LyapunovEquations| replace:: :class:`LyapunovEquations <pymor.solvers.matrix_equations.equations.LyapunovEquation>`
.. |LyapunovEquation| replace:: :class:`~pymor.solvers.matrix_equations.equations.LyapunovEquation`
.. |LyapunovSolverLR| replace:: :class:`~pymor.solvers.matrix_equations.interface.LyapunovSolverLR`
.. |LyapunovSolver| replace:: :class:`~pymor.solvers.matrix_equations.interface.LyapunovSolver`
.. |MoebiusTransformations| replace:: :class:`MoebiusTransformations <pymor.models.transforms.MoebiusTransformation>`
.. |MoebiusTransformation| replace:: :class:`~pymor.models.transforms.MoebiusTransformation`
.. |Mu| replace:: :class:`~pymor.parameters.base.Mu`
.. |NumPy arrays| replace:: :class:`NumPy arrays <numpy.ndarray>`
.. |NumPy array| replace:: :class:`NumPy array <numpy.ndarray>`
.. |NumPy| replace:: :mod:`NumPy <numpy>`
.. |NumpyCirculantOperators| replace:: :class:`HankelOperators <pymor.operators.numpy.NumpyCirculantOperator>`
.. |NumpyCirculantOperator| replace:: :class:`~pymor.operators.numpy.NumpyCirculantOperator`
.. |NumpyGenericOperator| replace:: :class:`~pymor.operators.numpy.NumpyGenericOperator`
.. |NumpyHankelOperators| replace:: :class:`HankelOperators <pymor.operators.numpy.NumpyHankelOperator>`
.. |NumpyHankelOperator| replace:: :class:`~pymor.operators.numpy.NumpyHankelOperator`
.. |NumpyMatrixBasedOperators| replace:: :class:`NumpyMatrixBasedOperators <pymor.operators.numpy.NumpyMatrixBasedOperator>`
.. |NumpyMatrixBasedOperator| replace:: :class:`~pymor.operators.numpy.NumpyMatrixBasedOperator`
.. |NumpyMatrixOperators| replace:: :class:`NumpyMatrixOperators <pymor.operators.numpy.NumpyMatrixOperator>`
.. |NumpyMatrixOperator| replace:: :class:`~pymor.operators.numpy.NumpyMatrixOperator`
.. |NumpyToeplitzOperators| replace:: :class:`HankelOperators <pymor.operators.numpy.NumpyToeplitzOperator>`
.. |NumpyToeplitzOperator| replace:: :class:`~pymor.operators.numpy.NumpyToeplitzOperator`
.. |NumpyVectorArrays| replace:: :class:`NumpyVectorArrays <pymor.vectorarrays.numpy.NumpyVectorArray>`
.. |NumpyVectorArray| replace:: :class:`~pymor.vectorarrays.numpy.NumpyVectorArray`
.. |NumpyVectorSpaces| replace:: :func:`NumpyVectorSpaces <pymor.vectorarrays.numpy.NumpyVectorSpace>`
.. |NumpyVectorSpace| replace:: :func:`~pymor.vectorarrays.numpy.NumpyVectorSpace`
.. |OnedGrid| replace:: :class:`~pymor.discretizers.builtin.grids.oned.OnedGrid`
.. |OrderedDict| replace:: :class:`~collections.OrderedDict`
.. |PHLTIModels| replace:: :class:`PHLTIModels <pymor.models.iosys.PHLTIModel>`
.. |PHLTIModel| replace:: :class:`~pymor.models.iosys.PHLTIModel`
.. |Parameter values| replace:: :class:`Parameter values <pymor.parameters.base.Mu>`
.. |Parameter value| replace:: :class:`Parameter value <pymor.parameters.base.Mu>`
.. |ParameterFunctionals| replace:: :class:`ParameterFunctionals <pymor.parameters.functionals.ParameterFunctional>`
.. |ParameterFunctional| replace:: :class:`~pymor.parameters.functionals.ParameterFunctional`
.. |ParameterSpaces| replace:: :class:`ParameterSpaces <pymor.parameters.base.ParameterSpace>`
.. |ParameterSpace| replace:: :class:`ParameterSpace <pymor.parameters.base.ParameterSpace>`
.. |Parameters| replace:: :class:`~pymor.parameters.base.Parameters`
.. |Parameter| replace:: :class:`Parameter <pymor.parameters.base.Parameters>`
.. |ParametricObjects| replace:: :class:`ParametricObjects <pymor.parameters.base.ParametricObject>`
.. |ParametricObject| replace:: :class:`~pymor.parameters.base.ParametricObject`
.. |PoleResidueTransferFunctions| replace:: :class:`PoleResidueTransferFunctions <pymor.models.pole_residue.PoleResidueTransferFunction>`
.. |PoleResidueTransferFunction| replace:: :class:`~pymor.models.pole_residue.PoleResidueTransferFunction`
.. |PolygonalDomain| replace:: :class:`~pymor.analyticalproblems.domaindescriptions.PolygonalDomain`
.. |PositiveRiccatiEquations| replace:: :class:`PositiveRiccatiEquations <pymor.solvers.matrix_equations.equations.PositiveRiccatiEquation>`
.. |PositiveRiccatiEquation| replace:: :class:`~pymor.solvers.matrix_equations.equations.PositiveRiccatiEquation`
.. |PositiveRiccatiSolverLR| replace:: :class:`~pymor.solvers.matrix_equations.interface.PositiveRiccatiSolverLR`
.. |PositiveRiccatiSolver| replace:: :class:`~pymor.solvers.matrix_equations.interface.PositiveRiccatiSolver`
.. |QuadraticHamiltonianModel| replace:: :class:`~pymor.models.symplectic.QuadraticHamiltonianModel`
.. |RNG| replace:: :class:`random number generator <pymor.tools.random.RNG>`
.. |RandomizedRangeFinder| replace:: :class:`randmomized range finder <pymor.algorithms.rand_la.RandomizedRangeFinder>`
.. |RectDomain| replace:: :class:`~pymor.analyticalproblems.domaindescriptions.RectDomain`
.. |RectGrid| replace:: :class:`~pymor.discretizers.builtin.grids.rect.RectGrid`
.. |RiccatiEquations| replace:: :class:`RiccatiEquations <pymor.solvers.matrix_equations.equations.RiccatiEquation>`
.. |RiccatiEquation| replace:: :class:`~pymor.solvers.matrix_equations.equations.RiccatiEquation`
.. |RiccatiSolverLR| replace:: :class:`~pymor.solvers.matrix_equations.interface.RiccatiSolverLR`
.. |RiccatiSolver| replace:: :class:`~pymor.solvers.matrix_equations.interface.RiccatiSolver`
.. |RuleTables| replace:: :class:`RuleTables <pymor.algorithms.rules.RuleTable>`
.. |RuleTable| replace:: :class:`~pymor.algorithms.rules.RuleTable`
.. |SaddlePointModel| replace:: :class:`~pymor.models.saddle_point.SaddlePointModel`
.. |SciPy linalg| replace:: :mod:`SciPy linalg <scipy.linalg>`
.. |SciPy spmatrices| replace:: :class:`SciPy spmatrices <scipy.sparse.spmatrix>`
.. |SciPy spmatrix| replace:: :class:`SciPy spmatrix <scipy.sparse.spmatrix>`
.. |SciPy| replace:: :mod:`SciPy <scipy>`
.. |Scipy spmatrices| replace:: :class:`SciPy spmatrices <scipy.sparse.spmatrix>`
.. |Scipy spmatrix| replace:: :class:`SciPy spmatrix <scipy.sparse.spmatrix>`
.. |SecondOrderModels| replace:: :class:`SecondOrderModels <pymor.models.iosys.SecondOrderModel>`
.. |SecondOrderModel| replace:: :class:`~pymor.models.iosys.SecondOrderModel`
.. |SelectionOperator| replace:: :class:`~pymor.operators.constructions.SelectionOperator`
.. |Solvers| replace:: :attr:`Solvers <pymor.solvers.interface.Solver>`
.. |Solver| replace:: :attr:`~pymor.solvers.interface.Solver`
.. |StationaryModels| replace:: :class:`StationaryModels <pymor.models.basic.StationaryModel>`
.. |StationaryModel| replace:: :class:`~pymor.models.basic.StationaryModel`
.. |StationaryProblems| replace:: :class:`StationaryProblems <pymor.analyticalproblems.elliptic.StationaryProblem>`
.. |StationaryProblem| replace:: :class:`~pymor.analyticalproblems.elliptic.StationaryProblem`
.. |SylvesterEquations| replace:: :class:`SylvesterEquations <pymor.solvers.matrix_equations.equations.SylvesterEquation>`
.. |SylvesterEquation| replace:: :class:`~pymor.solvers.matrix_equations.equations.SylvesterEquation`
.. |SylvesterSolver| replace:: :class:`~pymor.solvers.matrix_equations.interface.SylvesterSolver`
.. |SymplecticBasis| replace:: :class:`~pymor.algorithms.symplectic.SymplecticBasis`
.. |TimeDiscreteFunction| replace:: :class:`~pymor.analyticalproblems.functions.TimeDiscreteFunction`
.. |TorusDomain| replace:: :class:`~pymor.analyticalproblems.domaindescriptions.TorusDomain`
.. |TransferFunctions| replace:: :class:`TransferFunctions <pymor.models.transfer_function.TransferFunction>`
.. |TransferFunction| replace:: :class:`~pymor.models.transfer_function.TransferFunction`
.. |TriaGrid| replace:: :class:`~pymor.discretizers.builtin.grids.tria.TriaGrid`
.. |UnstructuredTriangleGrid| replace:: :class:`~pymor.discretizers.builtin.grids.unstructured.UnstructuredTriangleGrid`
.. |VectorArrayOperators| replace:: :class:`VectorArrayOperators <pymor.operators.constructions.VectorArrayOperator>`
.. |VectorArrayOperator| replace:: :class:`~pymor.operators.constructions.VectorArrayOperator`
.. |VectorFunctional| replace:: :class:`~pymor.operators.constructions.VectorFunctional`
.. |VectorOperator| replace:: :class:`~pymor.operators.constructions.VectorOperator`
.. |ZeroOperator| replace:: :class:`~pymor.operators.constructions.ZeroOperator`
.. |analytical problems| replace:: :mod:`analytical problems <pymor.analyticalproblems>`
.. |analytical problem| replace:: :mod:`analytical problem <pymor.analyticalproblems>`
.. |array| replace:: :class:`NumPy array <numpy.ndarray>`
.. |defaults| replace:: :mod:`~pymor.core.defaults`
.. |default| replace:: :mod:`default <pymor.core.defaults>`
.. |discretize_domain_default| replace:: :func:`~pymor.discretizers.builtin.domaindiscretizers.default.discretize_domain_default`
.. |parameter values| replace:: :class:`parameter values <pymor.parameters.base.Mu>`
.. |parameter value| replace:: :class:`parameter value <pymor.parameters.base.Mu>`
.. |parametric| replace:: :attr:`~pymor.parameters.base.ParametricObject.parametric`
.. |project| replace:: :func:`~pymor.algorithms.projection.project`
.. |rules| replace:: :class:`rules <pymor.algorithms.rules.rule>`
.. |rule| replace:: :class:`~pymor.algorithms.rules.rule`
"""  # noqa: E501

substitutions = interfaces + common

# list of (key, jinja_safe_key, substitution_value)
jinja_subst = []
for line in substitutions.split('\n'):
    if line == '':
        continue
    key, subst = line.split(' replace:: ')
    key = key.strip()
    key = key.replace('.. |', '').replace('|', '')
    subst = subst.replace(':', '{', 1).replace(':', '}', 2)
    jinja_subst.append((key, key.replace(' ', '_'), subst))

inline_directives = ['math', 'meth', 'class', 'ref', 'mod', 'attr', 'doc', ]

if __name__ == '__main__':
    with open('rst_to_myst.sed', 'w') as out:
        for dr in inline_directives:
            out.write(f's;:{dr}:;{{{dr}}};g\n')
        l = '{{\\ '
        r = '\\ }}'
        for key, safe_key, _ in jinja_subst:
            out.write(f's;|{key}|;{l}{safe_key}{r};g\n')

myst_substitutions = {safe_key: subst for _, safe_key, subst in jinja_subst}

// clang-format off
#include "../../py_wrapper.hpp"
#include "../../../gpr/potentials/EAMPotential.h"
// clang-format on

typedef Eigen::Matrix<double, Eigen::Dynamic, 3> AtomMatrix;
void py_eampotential(py::module_ &m) {
    py::class_<pot::EAMPotential>(m, "EAMPotential")
        .def(py::init<>())
        .def("energy_and_forces",
             [](pot::EAMPotential &self, long nAtoms, gpr::Coord positions, Eigen::Matrix3d box)
                 -> std::pair<double, AtomMatrix> {
                 AtomMatrix forces = AtomMatrix::Constant(nAtoms, 3, 0);
                 Eigen::VectorXi atomicNrs = Eigen::VectorXi::Constant(nAtoms, 0);
                 int *atnrs = atomicNrs.data();
                 double *pos = positions.getInternalVector().data();
                 double *frcs = forces.data();
                 double *bx = box.data();
                 double energy{0};
                 // FORCES NEED ONLY THE FIXED POSITIONS
                 // ENERGIES NEED ALL POSITIONS!!!!
                 // TODO: !!! BUG: !!! XXX: !!!!!!
                 self.force(nAtoms, pos, atnrs, frcs, &energy, bx, 1);
                 return std::make_pair(energy, forces);
             })
        .def("__repr__", [](pot::EAMPotential &self) { return "<GPR EAMPotential>"s; });
}

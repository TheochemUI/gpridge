// SPDX-License-Identifier: MIT
// Singleton managing MPI, DBCSR, and CHOLMOD state for the sparse backend.

#ifndef GPR_LINALG_DBCSRSTATE_H_
#define GPR_LINALG_DBCSRSTATE_H_

#include <vector>

#include <mpi.h>
#include <suitesparse/cholmod.h>
#include "dbcsr.h"

#include "../../backend/Macros.h"

namespace gpr {
namespace linalg {

class DBCSRState {
public:
    static DBCSRState& instance();

    // Set block structure from GP derivative dimensions
    // n_blocks = number of observations, block_size = 1 + n_derivatives
    void setBlockStructure(int n_blocks, int block_size);

    // Convert dense EigenMatrix to CHOLMOD sparse (column-compressed)
    cholmod_sparse* eigenToCholmod(const EigenMatrix& A);

    // Convert dense EigenMatrix to DBCSR block-sparse (with thresholding)
    dbcsr_matrix eigenToDBCSR(const EigenMatrix& A, const char* name,
                               bool threshold = false);

    // Convert DBCSR back to dense EigenMatrix
    EigenMatrix dbcsrToEigen(dbcsr_matrix m, int n);

    // Convert CHOLMOD dense to Eigen VectorXd
    Eigen::VectorXd cholmodToEigenVec(cholmod_dense* x, int n);

    // Free CHOLMOD sparse matrix
    void freeCholmod(cholmod_sparse* A);

    // Accessors
    cholmod_common* cholmodCommon() { return &cholmod_c_; }
    MPI_Comm cartComm() const { return cart_comm_; }
    dbcsr_distribution distribution() const { return dist_; }
    int blockSize() const { return block_size_; }
    int numBlocks() const { return n_blocks_; }
    double blockThreshold() const { return block_threshold_; }

    // Cached precision matrix
    void cachePrecisionDBCSR(dbcsr_matrix P);
    dbcsr_matrix cachedPrecision() const { return cached_P_; }
    bool hasCachedPrecision() const { return has_cached_P_; }

    // Cached CHOLMOD factor (from last Cholesky decomposition)
    void cacheCholmodFactor(cholmod_factor* f);
    cholmod_factor* cachedFactor() const { return cached_factor_; }
    bool hasCachedFactor() const { return cached_factor_ != nullptr; }

private:
    DBCSRState();
    ~DBCSRState();
    DBCSRState(const DBCSRState&) = delete;
    DBCSRState& operator=(const DBCSRState&) = delete;

    void initMPI();
    void initDBCSR();
    void initCHOLMOD();

    MPI_Comm cart_comm_ = MPI_COMM_NULL;
    cholmod_common cholmod_c_;
    dbcsr_distribution dist_ = nullptr;

    std::vector<int> blk_sizes_;
    std::vector<int> row_dist_;
    std::vector<int> col_dist_;
    int n_blocks_ = 0;
    int block_size_ = 0;
    double block_threshold_ = 1e-4;

    dbcsr_matrix cached_P_ = nullptr;
    bool has_cached_P_ = false;
    cholmod_factor* cached_factor_ = nullptr;

    bool mpi_initialized_ = false;
    bool dbcsr_initialized_ = false;
    bool cholmod_initialized_ = false;
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_DBCSRSTATE_H_

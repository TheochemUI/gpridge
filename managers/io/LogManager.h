// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * Log.h
 *
 *  Created on: 17 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef MANAGERS_IO_LOGMANAGER_H_
#define MANAGERS_IO_LOGMANAGER_H_

#include <iostream>

#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#endif

namespace gpr {
namespace io {

/**
 * @brief Responsible for logging.
 */
class LogManager {
public:
    LogManager() { }
    ~LogManager() { }

    /**
     * @brief Switch the log on or off. A log starts enabled. A disabled log
     * discards what is written to it.
     */
    inline void setEnabled(bool enabled) noexcept
    {
        enabled_ = enabled;
    }

    [[nodiscard]] inline bool enabled() const noexcept
    {
        return enabled_;
    }

    /**
     * @brief Writes data to the log.
     * @param data Data.
     * @return Reference to \e this.
     */
    template <typename T>
    inline LogManager& operator<<(const T& data)
    {
        if (!enabled_) return *this;
#ifdef GPR_LINALG_SCALAPACK
        int rank = 0;
        int init = 0;
        MPI_Initialized(&init);
        if (init) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank != 0) return *this;
#endif
        std::clog << data;
        return *this;
    }

private:
    bool enabled_ = true;
};

} /* namespace io */
} /* namespace gpr */

#endif /* MANAGERS_IO_LOGMANAGER_H_ */

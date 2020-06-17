/*
 * ErrorManager.h
 *
 *  Created on: 17 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef MANAGERS_IO_ERRORMANAGER_H_
#define MANAGERS_IO_ERRORMANAGER_H_

#include <iostream>

namespace io {
class ErrorManager {
public:
    ErrorManager() { }
    ~ErrorManager() { }

    /**
     * \brief Writes data to the log.
     * @param data Data.
     * @return Reference to \e this.
     */
    template <typename T>
    inline ErrorManager& operator<<(const T &data) {
        // TODO: Implement logging into the file and/or stdout here
        std::cerr << data;
        return *this;
    }
};
}

#endif /* MANAGERS_IO_ERRORMANAGER_H_ */

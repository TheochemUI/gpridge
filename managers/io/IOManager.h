/*
 * IOManager.h
 *
 *  Created on: 17 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef MANAGERS_IO_IOMANAGER_H_
#define MANAGERS_IO_IOMANAGER_H_

#include <regex>
#include <vector>
#include "../../structures/Structures.h"

namespace io {

class IOManager {
public:
    IOManager();
    virtual ~IOManager();

    /**
     * \brief Reads data from the input file and populates structure of \e parameters.
     * The input file may have empty lines and in-line comments that should start with "%"
     * character. The values should be assigned to variable using the assignment operator "=".
     * @param file_name Name of the input file.
     * @param parameters Structure of parameters
     */
    void readInputFile(const std::string file_name, Parameters &parameters);

private:
    /**
     * \brief Splits the given string using the regular expression.
     * @param str String to split.
     * @param _regex Regular expression.
     * @return Vector of strings.
     */
    inline std::vector<std::string> splitString(const std::string &str, const std::string _regex);
};

} /* namespace io */

#include "IOManager.inl"

#endif /* MANAGERS_IO_IOMANAGER_H_ */

/*
 * IOManager.inl
 *
 *  Created on: 17 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef MANAGERS_IO_FILEMANAGER_INL_
#define MANAGERS_IO_FILEMANAGER_INL_

namespace io {

inline std::vector<std::string> FileManager::splitString(const std::string &str, std::string _regex) {
    std::regex re(_regex);
    std::sregex_token_iterator re_it(str.begin(), str.end(), re, -1);
    return std::vector<std::string>(re_it, std::sregex_token_iterator());
}

}

#endif /* MANAGERS_IO_FILEMANAGER_INL_ */

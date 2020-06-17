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

template <typename T>
void FileManager::convertStringToValue(std::map<std::string, std::vector<std::string> > &input_data,
        Pair<T> &parameters) {

    if (input_data.find(parameters.key) != input_data.end()) {
        if (typeid(parameters.value) == typeid(int))
            parameters.value = std::atoi(input_data[parameters.key][0].c_str());
        if (typeid(parameters.value) == typeid(double))
            parameters.value = std::atof(input_data[parameters.key][0].c_str());
    }
}

template <typename T>
void FileManager::convertStringToString(std::map<std::string, std::vector<std::string> > &input_data,
        Pair<T> &parameters) {

    if (input_data.find(parameters.key) != input_data.end()) {
        parameters.value = input_data[parameters.key][0];
    }
}

template <typename T>
void FileManager::convertStringToValueArray(std::map<std::string, std::vector<std::string> > &input_data,
        Pair<T> &parameters) {

    if (input_data.find(parameters.key) != input_data.end()) {
        for(size_t n = 0; n < input_data[parameters.key].size(); ++n) {
            if (typeid(parameters.value[0]) == typeid(int))
                parameters.value[n] = std::atoi(input_data[parameters.key][n].c_str());
            if (typeid(parameters.value[0]) == typeid(double))
                parameters.value[n] = std::atof(input_data[parameters.key][n].c_str());
        }
    }
}

template <typename T>
void FileManager::convertStringToStringArray(std::map<std::string, std::vector<std::string> > &input_data,
        Pair<T> &parameters) {

    if (input_data.find(parameters.key) != input_data.end()) {
        for(size_t n = 0; n < input_data[parameters.key].size(); ++n) {
            parameters.value[n] = input_data[parameters.key][n];
        }
    }
}

}

#endif /* MANAGERS_IO_FILEMANAGER_INL_ */

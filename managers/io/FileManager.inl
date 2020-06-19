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

template <typename T>
void FileManager::readDataFile(const std::string file_name,
        std::map<std::string, gpr::Field<T>*> &data) {

    std::ifstream is;
    std::string line;
    char split_char = ' ';

    is.open(file_name.c_str(), std::ios::in);

    assert((
            (void)("Input file cannot be opened"), is.is_open()
            ));

    // Read the file line-by-line
    while(std::getline(is, line)) {
        // Process the line only if it is not empty
        if (!line.empty()) {
            std::vector<std::string> split_line;
            std::string key = "";

            split_line = splitString(line, std::string(1, split_char));

            key = split_line[0];

            if (data.find(key) != data.end()) {
//                gpr::Field<T>* field = data[key];
                Index_t counter = 0;

                std::cout << key << " : " << data[key]->getSize() << "\n";
                data[key]->resize(std::atoi(split_line[1].c_str()),
                                 std::atoi(split_line[2].c_str()));

                std::cout << key << " : " << data[key]->getSize() << "\n---\n";
                // Get data
                std::getline(is, line);

                assert((
                        (void)("Cannot read values from the data file"),
                        !line.empty()
                        ));

                split_line.clear();
                split_line = splitString(line, std::string(1, split_char));

//                counter = 0;
//                for(std::string value : split_line) {
//                    data[key]->operator ()(counter) = std::atof(value.c_str());
//                    ++counter;
//                }
            }
        }
    }

    is.close();

    for(std::map<std::string, gpr::Field<double>*>::iterator it = data.begin();
        it != data.end(); ++it) {
        std::cout << it->first << "\n";
    }

//    for(std::pair<std::string, gpr::Field<T>*> elt : data) {
//        std::cout << elt.first << "\n";
////        for(size_t n = 0; n < elt.second->getSize(); ++n)
////            std::cout << elt.second->operator()(n) << " ";
//        std::cout << std::endl;
//    }
}

}

#endif /* MANAGERS_IO_FILEMANAGER_INL_ */

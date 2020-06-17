/*
 * FileManager.cpp
 *
 *  Created on: 17 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include <iostream>
#include <fstream>
#include <cassert>
#include <map>
#include "FileManager.h"

namespace io {

FileManager::FileManager() {
    // TODO Auto-generated constructor stub

}

FileManager::~FileManager() {
    // TODO Auto-generated destructor stub
}

void FileManager::readInputFile(const std::string file_name, Parameters &parameters) {

    std::ifstream is;
    std::string line;
    std::map<std::string, std::string> input_data;

    std::string comment_char = "%";             // Change these two characters to modify the
    std::string assignment_char = "=";          // comment symbol and the assignment operator

    is.open(file_name.c_str(), std::ios::in);

    assert((
            (void)("Input file cannot be opened"), is.is_open()
            ));

    // Read the file line-by-line
    while(std::getline(is, line)) {
        // Process the line only if it is not empty
        if (!line.empty()) {
            std::vector<std::string> split_line;
            size_t comment_pos = 0;

            // Remove all tabs and white spaces if there are any
            line.erase (std::remove (line.begin(), line.end(), '\t'), line.end());
            line.erase (std::remove (line.begin(), line.end(), ' '), line.end());

            // Skip the following steps if the line is a comment
            if (line[0] == comment_char[0])
                continue;

            // Check and remove any characters after (and including) the comment indicator
            comment_pos = line.find_first_of(comment_char);
            if (comment_pos != std::string::npos)
                line.erase(line.begin() + comment_pos, line.end());

            // Split the line using whitespace
            split_line = splitString(line, assignment_char);

            // The resulting string should contain exactly tow elements, otherwise
            // something went wrong
            assert((
                    (void )("Something went wrong when parsing the input file"),
                    split_line.size() == 2
                    ));

            // Add the result to the map
            input_data[split_line[0]] = split_line[1];
        }
    }

    // Populate the structure here
    if (input_data.find(parameters.a.first) != input_data.end())
        parameters.a.second = std::atoi(input_data[parameters.a.first].c_str());

    if (input_data.find(parameters.b.first) != input_data.end())
        parameters.b.second = std::atof(input_data[parameters.b.first].c_str());

    if (input_data.find(parameters.str.first) != input_data.end())
        parameters.str.second = input_data[parameters.str.first];

    is.close();
}

} /* namespace io */

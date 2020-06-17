/*
 * Structures.h
 *
 *  Created on: 17 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef STRUCTURES_STRUCTURES_H_
#define STRUCTURES_STRUCTURES_H_

#include <string>

/**
 * \brief Structure of the input parameters.
 * All input parameters are pairs of string names and values.
 */
struct Parameters {
    std::pair<std::string, int> a = {"a", 0};
    std::pair<std::string, double> b = {"b", 0.0};
    std::pair<std::string, std::string> str = {"str", ""};
};



#endif /* STRUCTURES_STRUCTURES_H_ */

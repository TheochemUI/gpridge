/*
 * main.cpp
 *
 *  Created on: 28 May 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include <gtest/gtest.h>

#include "gpr/AtomicDimer.h"

int main(int argc, char **argv)
{
    int error = 0;
    
    ::testing::InitGoogleTest(&argc, argv);
    error = RUN_ALL_TESTS();
    
    atmd::AtomicDimer atomic_dimer;
    
    

    return error;
}

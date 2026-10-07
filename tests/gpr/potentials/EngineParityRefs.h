// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

// Reference geometries with the energy and forces the direct backend gave
// for them. A file holds one cell's frames:
//
//   label <cell>            model <name>        charge <q>   spin <m>
//   frame <name>
//   n <atoms>
//   box <9 numbers>
//   z <atoms integers>
//   pos <3 atoms numbers>
//   energy <E | nan>
//   forces <3 atoms numbers | nan>
//
// Numbers are written with 17 significant digits so a round trip is exact.

#ifndef GPR_TESTS_ENGINEPARITYREFS_H_
#define GPR_TESTS_ENGINEPARITYREFS_H_

#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace parity {

struct Frame {
    std::string name;
    std::vector<int> z;
    std::vector<double> box;  // 9
    std::vector<double> pos;  // 3n
    double energy = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> forces;  // 3n, empty when unset
};

struct Reference {
    std::string label;
    std::string model;
    int charge = 0;
    int spin = 1;
    std::vector<Frame> frames;
};

inline bool read(const std::string& path, Reference& out, std::string& err)
{
    std::ifstream in(path);
    if (!in) {
        err = "cannot open " + path;
        return false;
    }
    std::string line;
    Frame* frame = nullptr;
    out = {};
    while (std::getline(in, line)) {
        std::istringstream words(line);
        std::string key;
        if (!(words >> key)) continue;
        if (key == "label") {
            words >> out.label;
        } else if (key == "model") {
            words >> out.model;
        } else if (key == "charge") {
            words >> out.charge;
        } else if (key == "spin") {
            words >> out.spin;
        } else if (key == "frame") {
            out.frames.emplace_back();
            frame = &out.frames.back();
            words >> frame->name;
        } else if (frame == nullptr) {
            err = path + ": '" + key + "' before any frame";
            return false;
        } else if (key == "n") {
            std::size_t n = 0;
            words >> n;
            frame->z.reserve(n);
        } else if (key == "box") {
            frame->box.assign(9, 0.0);
            for (double& v: frame->box)
                words >> v;
        } else if (key == "z") {
            int v;
            while (words >> v)
                frame->z.push_back(v);
        } else if (key == "pos") {
            double v;
            while (words >> v)
                frame->pos.push_back(v);
        } else if (key == "energy") {
            std::string v;
            words >> v;
            frame->energy = v == "nan"
                                ? std::numeric_limits<double>::quiet_NaN()
                                : std::stod(v);
        } else if (key == "forces") {
            std::string v;
            while (words >> v) {
                if (v == "nan") {
                    frame->forces.clear();
                    break;
                }
                frame->forces.push_back(std::stod(v));
            }
        } else {
            err = path + ": unknown key '" + key + "'";
            return false;
        }
    }
    for (const Frame& f: out.frames) {
        if (f.pos.size() != 3 * f.z.size() || f.box.size() != 9) {
            err = path + ": frame " + f.name + " is inconsistent";
            return false;
        }
    }
    return true;
}

inline void write(const std::string& path, const Reference& ref)
{
    std::ofstream out(path);
    char buf[64];
    auto num = [&](double v) {
        std::snprintf(buf, sizeof buf, "%.17g", v);
        return std::string(buf);
    };
    out << "label " << ref.label << "\nmodel " << ref.model << "\ncharge "
        << ref.charge << "\nspin " << ref.spin << "\n";
    for (const Frame& f: ref.frames) {
        out << "frame " << f.name << "\nn " << f.z.size() << "\nbox";
        for (double v: f.box)
            out << ' ' << num(v);
        out << "\nz";
        for (int v: f.z)
            out << ' ' << v;
        out << "\npos";
        for (double v: f.pos)
            out << ' ' << num(v);
        out << "\nenergy " << (std::isnan(f.energy) ? "nan" : num(f.energy));
        out << "\nforces";
        if (f.forces.empty()) out << " nan";
        for (double v: f.forces)
            out << ' ' << num(v);
        out << "\n";
    }
}

}  // namespace parity

#endif

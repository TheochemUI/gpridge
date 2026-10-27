// The command-line options of gprn and gprd, their --help text and their
// reference pages must list the same set of flags.
#include <gtest/gtest.h>

#include <fstream>
#include <iterator>
#include <regex>
#include <set>
#include <sstream>
#include <string>

namespace {

std::string slurp(const char* path)
{
    std::ifstream in(path);
    EXPECT_TRUE(in.good()) << path << " must be readable from the source root";
    return std::string((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
}

std::set<std::string> matches(const std::string& text, const std::regex& re)
{
    std::set<std::string> out;
    for (std::sregex_iterator it(text.begin(), text.end(), re), end; it != end;
         ++it)
        out.insert((*it)[1].str());
    return out;
}

// Flags registered with the parser: the first string argument of a call that
// is not a rejection message, e.g. boolOpt("--x", ...) or Option("--x").
std::set<std::string> registered(const std::string& src)
{
    std::set<std::string> out;
    const std::regex re(R"re((\w+)\("(--[A-Za-z][A-Za-z0-9-]*)")re");
    for (std::sregex_iterator it(src.begin(), src.end(), re), end; it != end;
         ++it) {
        if ((*it)[1].str() == "rejectFlagValue") continue;
        out.insert((*it)[2].str());
    }
    return out;
}

std::set<std::string> missingFrom(const std::set<std::string>& wanted,
                                  const std::set<std::string>& have)
{
    std::set<std::string> out;
    for (const auto& f: wanted)
        if (!have.count(f)) out.insert(f);
    return out;
}

std::string join(const std::set<std::string>& flags)
{
    std::string out;
    for (const auto& f: flags)
        out += " " + f;
    return out;
}

// Every backticked flag on a table row of a reference page, so a row that
// names a flag and its negation (`--x` / `--no-x`) documents both.
std::set<std::string> documented(const std::string& page)
{
    std::set<std::string> out;
    std::istringstream lines(page);
    const std::regex flag(R"re(`(--[A-Za-z][A-Za-z0-9-]*))re");
    for (std::string line; std::getline(lines, line);) {
        if (line.rfind("|", 0) != 0) continue;
        for (std::sregex_iterator it(line.begin(), line.end(), flag), end;
             it != end; ++it)
            out.insert((*it)[1].str());
    }
    out.erase("--help");
    return out;
}

}  // namespace

TEST(CliReference, GprnHelpListsEveryRegisteredOption)
{
    const std::string src =
        slurp("main_neb.cpp") + slurp("gpr/cli/PotentialOptions.h");
    // kFlagDocs rows are {"Group", "--flag <arg>", "text"}; --help prints them.
    const auto help = matches(
        src, std::regex(R"re(\n\s*\{"[^"]+",\s*"(--[A-Za-z][A-Za-z0-9-]*))re"));
    auto reg = registered(src);
    reg.erase("--help");
    EXPECT_EQ(join(missingFrom(reg, help)), "")
        << "registered but absent from gprn --help";
}

TEST(CliReference, GprnReferencePageListsEveryRegisteredOption)
{
    auto reg =
        registered(slurp("main_neb.cpp") + slurp("gpr/cli/PotentialOptions.h"));
    reg.erase("--help");
    const auto page = documented(slurp("docs/cli_reference.md"));
    EXPECT_EQ(join(missingFrom(reg, page)), "")
        << "registered but absent from docs/cli_reference.md";
    EXPECT_EQ(join(missingFrom(page, reg)), "")
        << "documented in docs/cli_reference.md but not registered";
}

TEST(CliReference, GprdReferencePageListsEveryRegisteredOption)
{
    auto reg =
        registered(slurp("main.cpp") + slurp("gpr/cli/PotentialOptions.h"));
    reg.erase("--help");
    const auto page = documented(slurp("docs/cli_reference_gprd.md"));
    EXPECT_EQ(join(missingFrom(reg, page)), "")
        << "registered but absent from docs/cli_reference_gprd.md";
    EXPECT_EQ(join(missingFrom(page, reg)), "")
        << "documented in docs/cli_reference_gprd.md but not registered";
}

// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "ResolvedParams.h"

#include <cctype>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace gpr::cli {
namespace {

std::string escapeToml(const std::string& text)
{
    std::string out;
    out.reserve(text.size());
    for (unsigned char c: text) {
        if (c == '\\' || c == '"') {
            out.push_back('\\');
            out.push_back(static_cast<char>(c));
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\t') {
            out += "\\t";
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

void writeQuoted(std::ostream& out, const std::string& text)
{
    out << '"' << escapeToml(text) << '"';
}

struct TomlValue {
    enum class Kind { String, Array, Table };
    Kind kind = Kind::String;
    std::string text;
    std::vector<std::string> array;
    std::map<std::string, std::string> table;
};

struct TomlDocument {
    std::map<std::string, TomlValue> values;
};

class Parser {
public:
    explicit Parser(std::string text) : text_(std::move(text)) { }

    TomlDocument parse()
    {
        std::string table;
        while (skipSpace()) {
            if (peek() == '#') {
                skipLine();
                continue;
            }
            if (peek() == '[') {
                table = parseTableName();
                continue;
            }
            const std::string key = parseKey();
            expect('=');
            TomlValue value = parseValue();
            const std::string full = table.empty() ? key : table + "." + key;
            if (!document_.values.emplace(full, std::move(value)).second)
                fail("repeated key " + full);
        }
        return document_;
    }

private:
    bool skipSpace()
    {
        while (pos_ < text_.size()) {
            const char c = text_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
                continue;
            }
            return true;
        }
        return false;
    }

    void skipLine()
    {
        while (pos_ < text_.size() && text_[pos_] != '\n')
            ++pos_;
    }

    char peek() const
    {
        return pos_ < text_.size() ? text_[pos_] : '\0';
    }

    void expect(char wanted)
    {
        skipSpace();
        if (peek() != wanted) fail(std::string("expected '") + wanted + "'");
        ++pos_;
    }

    [[noreturn]] void fail(const std::string& message) const
    {
        throw std::invalid_argument("resolved parameters: " + message);
    }

    std::string parseKey()
    {
        skipSpace();
        if (peek() == '"') return parseString();
        const std::size_t begin = pos_;
        while (pos_ < text_.size()) {
            const unsigned char c = static_cast<unsigned char>(text_[pos_]);
            if (std::isalnum(c) || c == '_' || c == '-') {
                ++pos_;
                continue;
            }
            break;
        }
        if (begin == pos_) fail("missing key");
        return text_.substr(begin, pos_ - begin);
    }

    std::string parseTableName()
    {
        expect('[');
        const std::string name = parseKey();
        expect(']');
        return name;
    }

    TomlValue parseValue()
    {
        skipSpace();
        if (peek() == '"') {
            TomlValue value;
            value.kind = TomlValue::Kind::String;
            value.text = parseString();
            return value;
        }
        if (peek() == '[') return parseArray();
        fail("unsupported value");
    }

    TomlValue parseArray()
    {
        expect('[');
        TomlValue value;
        value.kind = TomlValue::Kind::Array;
        skipSpace();
        if (peek() == ']') {
            ++pos_;
            return value;
        }
        while (true) {
            skipSpace();
            if (peek() != '"') fail("array values are strings");
            value.array.push_back(parseString());
            skipSpace();
            if (peek() == ']') {
                ++pos_;
                return value;
            }
            expect(',');
        }
    }

    std::string parseString()
    {
        expect('"');
        std::string out;
        while (pos_ < text_.size()) {
            const char c = text_[pos_++];
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= text_.size()) fail("truncated escape");
            const char escaped = text_[pos_++];
            if (escaped == '\\' || escaped == '"')
                out.push_back(escaped);
            else if (escaped == 'n')
                out.push_back('\n');
            else if (escaped == 't')
                out.push_back('\t');
            else
                fail("unknown escape");
        }
        fail("unterminated string");
    }

    std::string text_;
    std::size_t pos_ = 0;
    TomlDocument document_;
};

TomlDocument readToml(const std::string& path)
{
    std::ifstream input(path);
    if (!input) throw std::invalid_argument("cannot open " + path);
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return Parser(buffer.str()).parse();
}

std::string readFile(const std::string& path)
{
    std::ifstream input(path);
    if (!input) throw std::invalid_argument("cannot open " + path);
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

// A JSON subset: objects, arrays, strings, and the literals true, false, null.
struct Json {
    enum class Kind { String, Array, Object, Literal };
    Kind kind = Kind::Literal;
    std::string text;
    std::vector<Json> array;
    std::map<std::string, Json> object;
};

class JsonParser {
public:
    explicit JsonParser(std::string text) : text_(std::move(text)) { }

    Json parse()
    {
        Json value = parseValue();
        skip();
        if (pos_ != text_.size()) fail("trailing JSON");
        return value;
    }

private:
    void skip()
    {
        while (pos_ < text_.size() &&
               std::isspace(static_cast<unsigned char>(text_[pos_])))
            ++pos_;
    }

    char peek()
    {
        skip();
        return pos_ < text_.size() ? text_[pos_] : '\0';
    }

    [[noreturn]] void fail(const std::string& message) const
    {
        throw std::invalid_argument("schema: " + message);
    }

    Json parseValue()
    {
        const char c = peek();
        if (c == '"') return Json{Json::Kind::String, parseString(), {}, {}};
        if (c == '[') return parseArray();
        if (c == '{') return parseObject();
        const std::size_t begin = pos_;
        while (pos_ < text_.size() &&
               std::isalpha(static_cast<unsigned char>(text_[pos_])))
            ++pos_;
        Json literal;
        literal.text = text_.substr(begin, pos_ - begin);
        if (literal.text != "true" && literal.text != "false" &&
            literal.text != "null")
            fail("unsupported JSON at '" + literal.text + "'");
        return literal;
    }

    Json parseArray()
    {
        if (peek() != '[') fail("expected array");
        ++pos_;
        Json value;
        value.kind = Json::Kind::Array;
        if (peek() == ']') {
            ++pos_;
            return value;
        }
        while (true) {
            value.array.push_back(parseValue());
            if (peek() == ']') {
                ++pos_;
                return value;
            }
            if (peek() != ',') fail("expected comma");
            ++pos_;
        }
    }

    Json parseObject()
    {
        if (peek() != '{') fail("expected object");
        ++pos_;
        Json value;
        value.kind = Json::Kind::Object;
        if (peek() == '}') {
            ++pos_;
            return value;
        }
        while (true) {
            if (peek() != '"') fail("expected key");
            const std::string key = parseString();
            if (peek() != ':') fail("expected colon");
            ++pos_;
            if (!value.object.emplace(key, parseValue()).second)
                fail("repeated key " + key);
            if (peek() == '}') {
                ++pos_;
                return value;
            }
            if (peek() != ',') fail("expected comma");
            ++pos_;
        }
    }

    std::string parseString()
    {
        if (peek() != '"') fail("expected string");
        ++pos_;
        std::string out;
        while (pos_ < text_.size()) {
            const char c = text_[pos_++];
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= text_.size()) fail("truncated escape");
            const char escaped = text_[pos_++];
            if (escaped == '"' || escaped == '\\' || escaped == '/')
                out.push_back(escaped);
            else if (escaped == 'n')
                out.push_back('\n');
            else if (escaped == 't')
                out.push_back('\t');
            else
                fail("unsupported JSON escape");
        }
        fail("unterminated string");
    }

    std::string text_;
    std::size_t pos_ = 0;
};

const Json* find(const Json& object, const std::string& key)
{
    if (object.kind != Json::Kind::Object) return nullptr;
    const auto found = object.object.find(key);
    return found == object.object.end() ? nullptr : &found->second;
}

std::string typeOf(const TomlValue& value)
{
    if (value.kind == TomlValue::Kind::String) return "string";
    if (value.kind == TomlValue::Kind::Array) return "array";
    return "object";
}

bool originAllowed(const std::string& origin, const Json& property)
{
    const Json* enumeration = find(property, "enum");
    if (enumeration == nullptr) {
        const Json* extra = find(property, "additionalProperties");
        if (extra != nullptr) enumeration = find(*extra, "enum");
    }
    if (enumeration == nullptr || enumeration->kind != Json::Kind::Array)
        return true;
    for (const Json& item: enumeration->array)
        if (item.kind == Json::Kind::String && item.text == origin) return true;
    return false;
}

}  // namespace

void writeResolvedParams(const std::string& path, const ResolvedRun& run)
{
    std::ostringstream out;
    out << "format = ";
    writeQuoted(out, "gpridge-resolved-params-1");
    out << "\ncommand = ";
    writeQuoted(out, run.command);
    out << "\nseed = ";
    writeQuoted(out, run.seed);
    out << "\nseed_origin = ";
    writeQuoted(out, run.seed_origin);
    out << "\noracle_calls = ";
    writeQuoted(out, run.oracle_calls);
    out << "\nargv = [\n";
    for (std::size_t i = 0; i < run.argv.size(); ++i) {
        out << "  ";
        writeQuoted(out, run.argv[i]);
        if (i + 1 != run.argv.size()) out << ',';
        out << '\n';
    }
    out << "]\n";

    auto table = [&](const char* name,
                     const std::map<std::string, std::string>& values) {
        out << "\n[" << name << "]\n";
        for (const auto& entry: values) {
            writeQuoted(out, entry.first);
            out << " = ";
            writeQuoted(out, entry.second);
            out << '\n';
        }
    };
    std::map<std::string, std::string> parameters;
    std::map<std::string, std::string> origins;
    for (const ResolvedField& field: run.fields) {
        parameters.emplace(field.key, field.value);
        origins.emplace(field.key, field.origin);
    }
    table("parameters", parameters);
    table("origins", origins);
    table("versions", run.versions);
    table("digests", run.digests);

    const std::string body = out.str();
    const std::string temporary = path + ".tmp";
    {
        std::ofstream file(temporary, std::ios::trunc);
        if (!file) throw std::invalid_argument("cannot write " + temporary);
        file << body;
        if (!file) throw std::invalid_argument("cannot write " + temporary);
    }
    if (std::rename(temporary.c_str(), path.c_str()) != 0)
        throw std::invalid_argument("cannot replace " + path);
}

ResolvedRun readResolvedParams(const std::string& path)
{
    const TomlDocument document = readToml(path);
    const auto require = [&](const std::string& key) -> const TomlValue& {
        const auto found = document.values.find(key);
        if (found == document.values.end())
            throw std::invalid_argument("resolved parameters lack " + key);
        return found->second;
    };
    const auto requireString = [&](const std::string& key) {
        const TomlValue& value = require(key);
        if (value.kind != TomlValue::Kind::String)
            throw std::invalid_argument(key + " is not a string");
        return value.text;
    };
    ResolvedRun run;
    if (requireString("format") != "gpridge-resolved-params-1")
        throw std::invalid_argument("unsupported resolved-parameter format");
    run.command = requireString("command");
    run.seed = requireString("seed");
    run.seed_origin = requireString("seed_origin");
    run.oracle_calls = requireString("oracle_calls");
    const TomlValue& argv = require("argv");
    if (argv.kind != TomlValue::Kind::Array)
        throw std::invalid_argument("argv is not an array");
    run.argv = argv.array;
    std::map<std::string, std::string> parameters;
    std::map<std::string, std::string> origins;
    for (const auto& entry: document.values) {
        const auto dot = entry.first.find('.');
        if (dot == std::string::npos) continue;
        const std::string table = entry.first.substr(0, dot);
        const std::string key = entry.first.substr(dot + 1);
        if (entry.second.kind != TomlValue::Kind::String)
            throw std::invalid_argument(entry.first + " is not a string");
        if (table == "parameters")
            parameters.emplace(key, entry.second.text);
        else if (table == "origins")
            origins.emplace(key, entry.second.text);
        else if (table == "versions")
            run.versions.emplace(key, entry.second.text);
        else if (table == "digests")
            run.digests.emplace(key, entry.second.text);
    }
    for (const auto& entry: parameters) {
        const auto origin = origins.find(entry.first);
        if (origin == origins.end())
            throw std::invalid_argument("origin missing for " + entry.first);
        run.fields.push_back({entry.first, entry.second, origin->second});
    }
    return run;
}

bool validateResolvedParams(const std::string& record_path,
                            const std::string& schema_path, std::string& error)
{
    try {
        const Json schema = JsonParser(readFile(schema_path)).parse();
        const TomlDocument record = readToml(record_path);
        const Json* required = find(schema, "required");
        const Json* properties = find(schema, "properties");
        if (required == nullptr || required->kind != Json::Kind::Array ||
            properties == nullptr || properties->kind != Json::Kind::Object)
            throw std::invalid_argument("schema has no required object");
        std::map<std::string, TomlValue> top;
        std::map<std::string, std::map<std::string, std::string>> tables;
        for (const auto& entry: record.values) {
            const auto dot = entry.first.find('.');
            if (dot == std::string::npos) {
                top.emplace(entry.first, entry.second);
                continue;
            }
            tables[entry.first.substr(0, dot)].emplace(
                entry.first.substr(dot + 1),
                entry.second.kind == TomlValue::Kind::String ? entry.second.text
                                                             : std::string());
        }
        for (const Json& name: required->array) {
            if (name.kind != Json::Kind::String)
                throw std::invalid_argument(
                    "schema required entry is not a string");
            if (!top.count(name.text) && !tables.count(name.text))
                throw std::invalid_argument("record lacks " + name.text);
        }
        const Json* closed = find(schema, "additionalProperties");
        const bool no_extra = closed != nullptr && closed->text == "false";
        for (const auto& entry: top) {
            const Json* property = find(*properties, entry.first);
            if (property == nullptr) {
                if (no_extra)
                    throw std::invalid_argument("unexpected " + entry.first);
                continue;
            }
            const Json* type = find(*property, "type");
            if (type == nullptr || type->kind != Json::Kind::String) continue;
            if (type->text == "string" &&
                entry.second.kind != TomlValue::Kind::String)
                throw std::invalid_argument(entry.first + " is not a string");
            if (type->text == "array" &&
                entry.second.kind != TomlValue::Kind::Array)
                throw std::invalid_argument(entry.first + " is not an array");
        }
        for (const auto& table: tables) {
            const Json* property = find(*properties, table.first);
            if (property == nullptr) {
                if (no_extra)
                    throw std::invalid_argument("unexpected " + table.first);
                continue;
            }
            const Json* type = find(*property, "type");
            if (type == nullptr || type->text != "object")
                throw std::invalid_argument(table.first + " is not an object");
            for (const auto& item: table.second) {
                if (!originAllowed(item.second, *property) &&
                    find(*property, "additionalProperties") != nullptr &&
                    find(*find(*property, "additionalProperties"), "enum") !=
                        nullptr)
                    throw std::invalid_argument(table.first + "." + item.first +
                                                " has origin '" + item.second +
                                                "'");
            }
        }
        error.clear();
        return true;
    } catch (const std::exception& failure) {
        error = failure.what();
        return false;
    }
}

}  // namespace gpr::cli

#include "Input/CaseInputLoader.h"
#include "Input/InputKeywords.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {

using json = nlohmann::json;

struct MeshFileData {
  json coordinates = json::array();
  json connectivity = json::array();
  std::vector<long long> element_tags;
  std::string problem;
};

std::string Trim(const std::string &text) {
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "";
  }
  const auto last = text.find_last_not_of(" \t\r\n");
  return text.substr(first, last - first + 1);
}

[[noreturn]] void InputError(const std::string &message) {
  throw std::runtime_error("Input error: " + message);
}

const json &RequireObjectField(const json &object, const std::string &key,
                               const std::string &context) {
  if (!object.is_object() || object.count(key) != 1 ||
      !object.at(key).is_object()) {
    InputError(context + " requires object '" + key + "'.");
  }
  return object.at(key);
}

const json &RequireField(const json &object, const std::string &key,
                         const std::string &context) {
  if (!object.is_object() || object.count(key) != 1) {
    InputError(context + " requires '" + key + "'.");
  }
  return object.at(key);
}

std::string RequireString(const json &object, const std::string &key,
                          const std::string &context) {
  const json &field = RequireField(object, key, context);
  if (!field.is_string() || field.get<std::string>().empty()) {
    InputError(context + " field '" + key + "' must be a non-empty string.");
  }
  return field.get<std::string>();
}

double RequireNumber(const json &object, const std::string &key,
                     const std::string &context) {
  const json &field = RequireField(object, key, context);
  if (!field.is_number()) {
    InputError(context + " field '" + key + "' must be numeric.");
  }
  const double value = field.get<double>();
  if (!std::isfinite(value)) {
    InputError(context + " field '" + key + "' must be finite.");
  }
  return value;
}

long long RequireInteger(const json &object, const std::string &key,
                         const std::string &context) {
  const json &field = RequireField(object, key, context);
  if (!field.is_number_integer()) {
    InputError(context + " field '" + key + "' must be an integer.");
  }
  return field.get<long long>();
}

void RejectField(const json &object, const std::string &key,
                 const std::string &context, const std::string &reason) {
  if (object.is_object() && object.count(key) == 1) {
    InputError("'" + context + "." + key + "' " + reason);
  }
}

std::filesystem::path ResolvePath(const std::string &path_text,
                                  const std::string &input_file) {
  std::filesystem::path path(path_text);
  if (!path.is_absolute()) {
    std::filesystem::path parent =
        std::filesystem::absolute(std::filesystem::path(input_file)).parent_path();
    path = parent / path;
  }
  return path.lexically_normal();
}

std::vector<std::string> ReadSection(std::ifstream &stream,
                                     const std::string &end_marker,
                                     const std::filesystem::path &path) {
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(stream, line)) {
    if (Trim(line) == end_marker) {
      return lines;
    }
    lines.push_back(line);
  }
  InputError("Gmsh file '" + path.string() + "' is missing " + end_marker +
             ".");
}

std::vector<std::string> Tokenize(const std::vector<std::string> &lines) {
  std::vector<std::string> tokens;
  for (const std::string &line : lines) {
    std::istringstream row(line);
    std::string token;
    while (row >> token) {
      tokens.push_back(token);
    }
  }
  return tokens;
}

template <typename T>
T ParseToken(const std::string &token, const std::string &context) {
  std::istringstream stream(token);
  T value{};
  char trailing = '\0';
  if (!(stream >> value) || (stream >> trailing)) {
    InputError("Invalid " + context + " value '" + token + "'.");
  }
  return value;
}

void AddNode(std::map<long long, std::array<double, 3>> &nodes, long long tag,
             double x, double y, double z,
             const std::filesystem::path &path) {
  if (tag <= 0) {
    InputError("Gmsh node tags must be positive in '" + path.string() + "'.");
  }
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
    InputError("Gmsh node coordinates must be finite in '" + path.string() +
               "'.");
  }
  if (!nodes.emplace(tag, std::array<double, 3>{x, y, z}).second) {
    InputError("Duplicate Gmsh node tag " + std::to_string(tag) + ".");
  }
}

void AddElement(std::vector<std::pair<long long, std::vector<long long>>> &elements,
                std::set<long long> &seen_tags, long long element_tag,
                int element_type, const std::vector<long long> &node_tags) {
  if (element_type != 2 && element_type != 3) {
    return;
  }
  const std::size_t expected_nodes = element_type == 2 ? 3 : 4;
  if (node_tags.size() != expected_nodes) {
    InputError("Gmsh element " + std::to_string(element_tag) + " has " +
               std::to_string(node_tags.size()) + " nodes; expected " +
               std::to_string(expected_nodes) + ".");
  }
  if (!seen_tags.insert(element_tag).second) {
    InputError("Duplicate Gmsh surface-element tag " +
               std::to_string(element_tag) + ".");
  }
  if (!elements.empty() && elements.front().second.size() != node_tags.size()) {
    InputError("Mixed triangular and quadrilateral fault elements are not "
               "supported in one Gmsh file.");
  }
  elements.emplace_back(element_tag, node_tags);
}

MeshFileData ReadGmsh(const std::filesystem::path &path) {
  std::ifstream stream(path);
  if (!stream) {
    InputError("Could not open Gmsh mesh file '" + path.string() + "'.");
  }

  std::string version;
  int binary_flag = -1;
  std::vector<std::string> node_lines;
  std::vector<std::string> element_lines;
  std::string line;
  while (std::getline(stream, line)) {
    const std::string marker = Trim(line);
    if (marker == "$MeshFormat") {
      if (!std::getline(stream, line)) {
        InputError("Gmsh file '" + path.string() +
                   "' has an incomplete MeshFormat section.");
      }
      std::istringstream format(line);
      int data_size = 0;
      if (!(format >> version >> binary_flag >> data_size)) {
        InputError("Could not read the Gmsh MeshFormat in '" + path.string() +
                   "'.");
      }
      if (binary_flag != 0) {
        InputError("Binary Gmsh files are not supported; export an ASCII .msh "
                   "file.");
      }
      ReadSection(stream, "$EndMeshFormat", path);
    } else if (marker == "$Nodes") {
      node_lines = ReadSection(stream, "$EndNodes", path);
    } else if (marker == "$Elements") {
      element_lines = ReadSection(stream, "$EndElements", path);
    }
  }
  if (version.empty() || node_lines.empty() || element_lines.empty()) {
    InputError("Gmsh file '" + path.string() +
               "' must contain MeshFormat, Nodes, and Elements sections.");
  }

  std::map<long long, std::array<double, 3>> nodes;
  std::vector<std::pair<long long, std::vector<long long>>> elements;
  std::set<long long> seen_element_tags;
  const int major_version = ParseToken<int>(version.substr(0, 1), "Gmsh version");

  if (major_version == 2) {
    const std::size_t node_count =
        ParseToken<std::size_t>(Trim(node_lines.front()), "Gmsh node count");
    if (node_lines.size() != node_count + 1) {
      InputError("Gmsh node count does not match the Nodes section in '" +
                 path.string() + "'.");
    }
    for (std::size_t i = 0; i < node_count; ++i) {
      std::istringstream row(node_lines[i + 1]);
      long long tag = 0;
      double x = 0.0, y = 0.0, z = 0.0;
      if (!(row >> tag >> x >> y >> z)) {
        InputError("Invalid Gmsh node row in '" + path.string() + "'.");
      }
      AddNode(nodes, tag, x, y, z, path);
    }

    const std::size_t element_count = ParseToken<std::size_t>(
        Trim(element_lines.front()), "Gmsh element count");
    if (element_lines.size() != element_count + 1) {
      InputError("Gmsh element count does not match the Elements section in '" +
                 path.string() + "'.");
    }
    for (std::size_t i = 0; i < element_count; ++i) {
      std::istringstream row(element_lines[i + 1]);
      long long tag = 0;
      int type = 0, number_of_tags = 0;
      if (!(row >> tag >> type >> number_of_tags) || number_of_tags < 0) {
        InputError("Invalid Gmsh element row in '" + path.string() + "'.");
      }
      long long ignored = 0;
      for (int tag_index = 0; tag_index < number_of_tags; ++tag_index) {
        if (!(row >> ignored)) {
          InputError("Incomplete Gmsh element tags for element " +
                     std::to_string(tag) + ".");
        }
      }
      if (type == 2 || type == 3) {
        const std::size_t node_count_for_type = type == 2 ? 3 : 4;
        std::vector<long long> element_nodes(node_count_for_type);
        for (long long &node_tag : element_nodes) {
          if (!(row >> node_tag)) {
            InputError("Incomplete connectivity for Gmsh element " +
                       std::to_string(tag) + ".");
          }
        }
        AddElement(elements, seen_element_tags, tag, type, element_nodes);
      }
    }
  } else if (major_version == 4) {
    const std::vector<std::string> node_tokens = Tokenize(node_lines);
    std::size_t cursor = 0;
    const auto next_node_token = [&](const std::string &context) -> std::string {
      if (cursor >= node_tokens.size()) {
        InputError("Incomplete Gmsh 4 Nodes section while reading " + context +
                   ".");
      }
      return node_tokens[cursor++];
    };
    const std::size_t block_count = ParseToken<std::size_t>(
        next_node_token("node-block count"), "Gmsh node-block count");
    const std::size_t total_node_count = ParseToken<std::size_t>(
        next_node_token("node count"), "Gmsh node count");
    next_node_token("minimum node tag");
    next_node_token("maximum node tag");
    for (std::size_t block = 0; block < block_count; ++block) {
      const int entity_dimension = ParseToken<int>(
          next_node_token("node entity dimension"), "Gmsh entity dimension");
      next_node_token("node entity tag");
      const int parametric = ParseToken<int>(
          next_node_token("node parametric flag"), "Gmsh parametric flag");
      const std::size_t nodes_in_block = ParseToken<std::size_t>(
          next_node_token("nodes in block"), "Gmsh nodes-in-block count");
      std::vector<long long> tags(nodes_in_block);
      for (long long &tag : tags) {
        tag = ParseToken<long long>(next_node_token("node tag"), "Gmsh node tag");
      }
      for (long long tag : tags) {
        const double x = ParseToken<double>(next_node_token("node x"), "Gmsh node x");
        const double y = ParseToken<double>(next_node_token("node y"), "Gmsh node y");
        const double z = ParseToken<double>(next_node_token("node z"), "Gmsh node z");
        for (int p = 0; p < (parametric ? entity_dimension : 0); ++p) {
          next_node_token("parametric node coordinate");
        }
        AddNode(nodes, tag, x, y, z, path);
      }
    }
    if (nodes.size() != total_node_count || cursor != node_tokens.size()) {
      InputError("Gmsh 4 node counts do not match the Nodes section in '" +
                 path.string() + "'.");
    }

    if (element_lines.empty()) {
      InputError("Empty Gmsh Elements section in '" + path.string() + "'.");
    }
    std::istringstream element_header(element_lines.front());
    std::size_t element_block_count = 0, total_element_count = 0;
    long long minimum_tag = 0, maximum_tag = 0;
    if (!(element_header >> element_block_count >> total_element_count >>
          minimum_tag >> maximum_tag)) {
      InputError("Invalid Gmsh 4 Elements header in '" + path.string() + "'.");
    }
    std::size_t line_index = 1;
    std::size_t rows_seen = 0;
    for (std::size_t block = 0; block < element_block_count; ++block) {
      if (line_index >= element_lines.size()) {
        InputError("Incomplete Gmsh 4 element block header.");
      }
      std::istringstream block_header(element_lines[line_index++]);
      int entity_dimension = 0, entity_tag = 0, element_type = 0;
      std::size_t elements_in_block = 0;
      if (!(block_header >> entity_dimension >> entity_tag >> element_type >>
            elements_in_block)) {
        InputError("Invalid Gmsh 4 element block header.");
      }
      for (std::size_t element = 0; element < elements_in_block; ++element) {
        if (line_index >= element_lines.size()) {
          InputError("Incomplete Gmsh 4 element block.");
        }
        std::istringstream row(element_lines[line_index++]);
        long long tag = 0;
        if (!(row >> tag)) {
          InputError("Invalid Gmsh 4 element row.");
        }
        if (element_type == 2 || element_type == 3) {
          const std::size_t element_node_count = element_type == 2 ? 3 : 4;
          std::vector<long long> element_nodes(element_node_count);
          for (long long &node_tag : element_nodes) {
            if (!(row >> node_tag)) {
              InputError("Incomplete connectivity for Gmsh element " +
                         std::to_string(tag) + ".");
            }
          }
          AddElement(elements, seen_element_tags, tag, element_type,
                     element_nodes);
        }
        ++rows_seen;
      }
    }
    if (rows_seen != total_element_count || line_index != element_lines.size()) {
      InputError("Gmsh 4 element counts do not match the Elements section in '" +
                 path.string() + "'.");
    }
  } else {
    InputError("Unsupported Gmsh version '" + version +
               "'. Use ASCII Gmsh 2.x or 4.x.");
  }

  if (elements.empty()) {
    InputError("Gmsh file '" + path.string() +
               "' contains no supported 2D triangle or quadrilateral elements.");
  }

  MeshFileData result;
  result.problem = elements.front().second.size() == 3 ? "triangle" : "rectangle";
  std::map<long long, std::size_t> compact_node_index;
  for (const auto &element : elements) {
    json row = json::array();
    for (long long node_tag : element.second) {
      const auto node = nodes.find(node_tag);
      if (node == nodes.end()) {
        InputError("Gmsh element " + std::to_string(element.first) +
                   " references missing node " + std::to_string(node_tag) +
                   ".");
      }
      auto inserted = compact_node_index.emplace(
          node_tag, compact_node_index.size());
      if (inserted.second) {
        result.coordinates.push_back(
            {node->second[0], node->second[1], node->second[2]});
      }
      row.push_back(inserted.first->second);
    }
    result.connectivity.push_back(row);
    result.element_tags.push_back(element.first);
  }
  return result;
}

std::vector<std::string> ParseCsvRow(const std::string &line) {
  std::vector<std::string> values;
  std::string value;
  bool quoted = false;
  for (std::size_t i = 0; i < line.size(); ++i) {
    const char character = line[i];
    if (character == '"') {
      if (quoted && i + 1 < line.size() && line[i + 1] == '"') {
        value.push_back('"');
        ++i;
      } else {
        quoted = !quoted;
      }
    } else if (character == ',' && !quoted) {
      values.push_back(Trim(value));
      value.clear();
    } else {
      value.push_back(character);
    }
  }
  if (quoted) {
    InputError("Unterminated quoted field in element-wise data file.");
  }
  values.push_back(Trim(value));
  return values;
}

const std::vector<std::string> &ElementColumns() {
  static const std::vector<std::string> columns = {
      "Element",
      "a-values",
      "b-values",
      "State evolution distances",
      "Porosity",
      "Initial plastic porosity",
      "Void compressibility",
      "Fluid Compressibility",
      "Permeability",
      "Sxx",
      "Syy",
      "Szz",
      "Sxy",
      "Sxz",
      "Syz",
      "Initial DDs 1",
      "Initial DDs 2",
      "Initial DDs 3",
      "Initial DDs rates 1",
      "Initial DDs rates 2",
      "Initial DDs rates 3",
      "Initial state variable",
      "Internal loads 1",
      "Internal loads 2",
      "Internal loads 3"};
  return columns;
}

using ElementRow = std::map<std::string, double>;

std::map<long long, ElementRow> ReadElementData(
    const std::filesystem::path &path) {
  std::ifstream stream(path);
  if (!stream) {
    InputError("Could not open element-wise data file '" + path.string() +
               "'.");
  }
  std::string line;
  std::vector<std::string> header;
  std::map<long long, ElementRow> rows;
  std::size_t line_number = 0;
  while (std::getline(stream, line)) {
    ++line_number;
    const std::string trimmed = Trim(line);
    if (trimmed.empty() || trimmed.front() == '#') {
      continue;
    }
    const std::vector<std::string> fields = ParseCsvRow(line);
    if (header.empty()) {
      header = fields;
      const std::vector<std::string> &required = ElementColumns();
      if (header != required) {
        InputError("Element-wise data header in '" + path.string() +
                   "' must contain the documented columns in their documented "
                   "order. Expected first column 'Element' and " +
                   std::to_string(required.size() - 1) + " property columns.");
      }
      continue;
    }
    if (fields.size() != header.size()) {
      InputError("Element-wise data row " + std::to_string(line_number) +
                 " has " + std::to_string(fields.size()) + " fields; expected " +
                 std::to_string(header.size()) + ".");
    }
    std::size_t consumed = 0;
    long long element_tag = 0;
    try {
      element_tag = std::stoll(fields[0], &consumed);
    } catch (const std::exception &) {
      InputError("Element value on row " + std::to_string(line_number) +
                 " must be an integer Gmsh element tag.");
    }
    if (consumed != fields[0].size()) {
      InputError("Element value on row " + std::to_string(line_number) +
                 " must be an integer Gmsh element tag.");
    }
    ElementRow row;
    for (std::size_t column = 1; column < header.size(); ++column) {
      double value = 0.0;
      consumed = 0;
      try {
        value = std::stod(fields[column], &consumed);
      } catch (const std::exception &) {
        InputError("Element-wise field '" + header[column] + "' on row " +
                   std::to_string(line_number) + " must be numeric.");
      }
      if (consumed != fields[column].size() || !std::isfinite(value)) {
        InputError("Element-wise field '" + header[column] + "' on row " +
                   std::to_string(line_number) + " must be finite and numeric.");
      }
      row.emplace(header[column], value);
    }
    if (!rows.emplace(element_tag, std::move(row)).second) {
      InputError("Duplicate Gmsh element tag " + std::to_string(element_tag) +
                 " in element-wise data file.");
    }
  }
  if (header.empty()) {
    InputError("Element-wise data file '" + path.string() + "' is empty.");
  }
  return rows;
}

json Repeated(double value, std::size_t count) {
  json values = json::array();
  for (std::size_t i = 0; i < count; ++i) {
    values.push_back(value);
  }
  return values;
}

json RepeatComponents(const json &object, const std::string &key,
                      std::size_t element_count,
                      const std::string &context) {
  const json &components = RequireField(object, key, context);
  if (!components.is_array() || components.size() != 3) {
    InputError(context + " field '" + key +
               "' must contain the three explicit (s1, s2, n) components.");
  }
  json values = json::array();
  for (const json &component : components) {
    if (!component.is_number() || !std::isfinite(component.get<double>())) {
      InputError(context + " field '" + key + "' must contain finite numbers.");
    }
  }
  for (std::size_t element = 0; element < element_count; ++element) {
    for (const json &component : components) {
      values.push_back(component);
    }
  }
  return values;
}

json ValuesByElement(const std::map<long long, ElementRow> &rows,
                     const std::vector<long long> &element_tags,
                     const std::string &column) {
  json values = json::array();
  for (long long tag : element_tags) {
    const auto row = rows.find(tag);
    if (row == rows.end()) {
      InputError("Element-wise data file has no row for Gmsh element " +
                 std::to_string(tag) + ".");
    }
    values.push_back(row->second.at(column));
  }
  return values;
}

json InterleavedValuesByElement(
    const std::map<long long, ElementRow> &rows,
    const std::vector<long long> &element_tags,
    const std::array<std::string, 3> &columns) {
  json values = json::array();
  for (long long tag : element_tags) {
    const auto row = rows.find(tag);
    if (row == rows.end()) {
      InputError("Element-wise data file has no row for Gmsh element " +
                 std::to_string(tag) + ".");
    }
    for (const std::string &column : columns) {
      values.push_back(row->second.at(column));
    }
  }
  return values;
}

void ValidateSolverParameters(const json &solver, const json &fluid_flow) {
  if (!solver.is_object()) {
    InputError("'Solver parameters' must be an object.");
  }
  const std::vector<std::string> numeric_fields = {
      "Initial time",
      "Maximum time",
      "Time step",
      "Maximum time step",
      "Time step amplification factor",
      "Time step reduction factor",
      "Tolerance RK",
      "Loading rate",
      "Adaptive time step constant"};
  for (const std::string &field : numeric_fields) {
    RequireNumber(solver, field, "Solver parameters");
  }
  RequireInteger(solver, "Export current solution every i time steps",
                 "Solver parameters");
  RequireInteger(solver, "Export stress every i time steps",
                 "Solver parameters");
  const std::string loading_mode =
      RequireString(solver, "Tectonic loading mode", "Solver parameters");
  RequireString(solver, "Operator backend", "Solver parameters");
  RequireString(solver, "problem_type", "Solver parameters");
  const std::string loading_token = EQSim::NormalizeKeyword(loading_mode);
  if (loading_token == "loadingvelocityvector") {
    RequireField(solver, "Loading velocity vector", "Solver parameters");
  } else if (loading_token == "regionalstressrate") {
    RequireField(solver, "Regional stress rate", "Solver parameters");
  }

  bool flow_enabled = false;
  if (fluid_flow.is_object() && fluid_flow.count("Flow") == 1) {
    if (!fluid_flow.at("Flow").is_boolean()) {
      InputError("Model parameters.Fluid flow.Flow must be boolean.");
    }
    flow_enabled = fluid_flow.at("Flow").get<bool>();
  } else if (fluid_flow.is_object() && fluid_flow.count("Type") == 1) {
    flow_enabled = EQSim::NormalizeKeyword(
                       RequireString(fluid_flow, "Type",
                                     "Model parameters.Fluid flow")) != "none";
  } else {
    InputError("Model parameters.Fluid flow must explicitly specify 'Flow' "
               "or 'Type'.");
  }
  if (flow_enabled) {
    RequireString(solver, "Pressure boundary condition", "Solver parameters");
    RequireString(solver, "Fluid pressure solver", "Solver parameters");
  }
}

void CanonicalizeHMatrixBackend(json &solver) {
  // The resolved case uses the current spelling. The original parameter
  // file is copied verbatim alongside it for reproducibility.
  auto canonicalize = [](json &object, const char *key) {
    auto value = object.find(key);
    if (value != object.end() && value->is_string() &&
        EQSim::NormalizeBackendToken(value->get<std::string>()) == "hmatrix") {
      *value = "hmatrix";
    }
  };
  canonicalize(solver, "Operator backend");
  canonicalize(solver, "Elastic operator backend");
  for (const auto *section : {"Off-fault poroelasticity",
                              "Off fault poroelasticity",
                              "OffFaultPoroelasticity"}) {
    auto off = solver.find(section);
    if (off == solver.end() || !off->is_object()) continue;
    for (const auto *key : {"Pressure backend", "Bulk pressure backend",
                            "Pressure operator backend",
                            "Bulk pressure operator backend"}) {
      canonicalize(*off, key);
    }
  }
}

std::string CurrentDate() {
  const std::time_t now = std::chrono::system_clock::to_time_t(
      std::chrono::system_clock::now());
  std::tm local{};
#if defined(_WIN32)
  localtime_s(&local, &now);
#else
  localtime_r(&now, &local);
#endif
  std::ostringstream text;
  text << std::put_time(&local, "%Y-%m-%d");
  return text.str();
}

}  // namespace

namespace EQSim {

NormalizedCaseInput NormalizeCaseInput(const json &input,
                                       const std::string &input_file) {
  NormalizedCaseInput result{input, false, {}};
  if (!input.is_object() || input.count("Mesh") != 1 ||
      !input.at("Mesh").is_object() ||
      input.at("Mesh").count("File") != 1) {
    return result;
  }
  result.split_format = true;

  RequireString(input, "Results path", "Input");
  RequireString(input, "Base name", "Input");
  RequireString(input, "Description", "Input");
  const json &mesh_input = RequireObjectField(input, "Mesh", "Input");
  const json &model_input =
      RequireObjectField(input, "Model parameters", "Input");
  const json &solver_input =
      RequireObjectField(input, "Solver parameters", "Input");
  const json &fluid_flow =
      RequireObjectField(model_input, "Fluid flow", "Model parameters");
  ValidateSolverParameters(solver_input, fluid_flow);

  const std::filesystem::path mesh_path = ResolvePath(
      RequireString(mesh_input, "File", "Mesh"), input_file);
  MeshFileData mesh = ReadGmsh(mesh_path);
  result.referenced_files.push_back(mesh_path);

  json normalized_mesh;
  normalized_mesh["Node coordinates"] = mesh.coordinates;
  normalized_mesh["Connectivity Nodes"] = mesh.connectivity;
  normalized_mesh["Interpolation order"] =
      RequireInteger(mesh_input, "Interpolation order", "Mesh");
  normalized_mesh["Kernel domain"] =
      RequireString(mesh_input, "Kernel domain", "Mesh");
  if (mesh_input.count("Problem") == 1) {
    const std::string declared_problem =
        RequireString(mesh_input, "Problem", "Mesh");
    if (NormalizeMeshProblemToken(declared_problem) != mesh.problem) {
      InputError("Mesh.Problem conflicts with the element type in '" +
                 mesh_path.string() + "'. Expected '" + mesh.problem + "'.");
    }
  }
  normalized_mesh["Problem"] = mesh.problem;

  const json &fault_input =
      RequireObjectField(model_input, "Fault properties", "Model parameters");
  const json &friction_input =
      RequireObjectField(fault_input, "Friction",
                         "Model parameters.Fault properties");
  const json &hydraulic_input = RequireObjectField(
      fault_input, "Hydraulic properties", "Model parameters.Fault properties");
  RejectField(friction_input, "Type", "Fault properties.Friction",
              "is not part of the split format; RSF is implicit.");
  for (const std::string &field :
       {"Porosity", "Initial plastic porosity", "Initial hydraulic aperture",
        "Void compressibility", "Permeability"}) {
    RejectField(fault_input, field, "Fault properties",
                "is ambiguous; place it inside 'Hydraulic properties'.");
  }
  RejectField(hydraulic_input, "Type", "Fault properties.Hydraulic properties",
              "is unnecessary because the first edition uses constant permeability.");

  json friction = friction_input;
  friction["Type"] = "Rate and State Friction";
  RequireString(friction_input, "Formulation", "Fault properties.Friction");
  friction["Reference friction coefficient"] =
      json::array({RequireNumber(friction_input, "Reference friction coefficient",
                                 "Fault properties.Friction")});
  friction["Reference velocities"] =
      json::array({RequireNumber(friction_input, "Reference velocities",
                                 "Fault properties.Friction")});

  const bool element_wise = model_input.count("Element-wise data file") == 1;
  json fault = fault_input;
  fault.erase("Hydraulic properties");
  fault["Friction"] = friction;
  json permeability;
  permeability["Type"] = "Constant";
  json fluid = RequireObjectField(model_input, "Fluid properties",
                                  "Model parameters");
  RequireString(fluid, "Rheology", "Model parameters.Fluid properties");
  RequireNumber(fluid, "Density", "Model parameters.Fluid properties");
  RequireNumber(fluid, "Viscosity", "Model parameters.Fluid properties");

  json model = model_input;
  const std::size_t element_count = mesh.element_tags.size();
  if (!element_wise) {
    friction["a-values"] = Repeated(
        RequireNumber(friction_input, "a-values", "Fault properties.Friction"),
        element_count);
    friction["b-values"] = Repeated(
        RequireNumber(friction_input, "b-values", "Fault properties.Friction"),
        element_count);
    friction["State evolution distances"] = Repeated(
        RequireNumber(friction_input, "State evolution distances",
                      "Fault properties.Friction"),
        element_count);
    fault["Friction"] = friction;
    fault["Porosity"] = Repeated(
        RequireNumber(hydraulic_input, "Porosity",
                      "Fault properties.Hydraulic properties"),
        element_count);
    fault["Initial plastic porosity"] = Repeated(
        RequireNumber(hydraulic_input, "Initial plastic porosity",
                      "Fault properties.Hydraulic properties"),
        element_count);
    fault["Initial hydraulic aperture"] = json::array({RequireNumber(
        hydraulic_input, "Initial hydraulic aperture",
        "Fault properties.Hydraulic properties")});
    fault["Void compressibility"] = Repeated(
        RequireNumber(hydraulic_input, "Void compressibility",
                      "Fault properties.Hydraulic properties"),
        element_count);
    permeability["Permeability"] = Repeated(
        RequireNumber(hydraulic_input, "Permeability",
                      "Fault properties.Hydraulic properties"),
        element_count);
    fault["Permeability"] = permeability;
    fluid["Fluid Compressibility"] = Repeated(
        RequireNumber(fluid, "Fluid Compressibility",
                      "Model parameters.Fluid properties"),
        element_count);

    const json &stress_input = RequireObjectField(
        model_input, "Fault in-situ conditions", "Model parameters");
    json stress;
    stress["Type"] = "Uniform";
    for (const std::string &component :
         {"Sxx", "Syy", "Szz", "Sxy", "Sxz", "Syz"}) {
      stress[component] = Repeated(
          RequireNumber(stress_input, component, "Fault in-situ conditions"),
          element_count);
    }
    const json &initial_input = RequireObjectField(
        model_input, "Initial conditions", "Model parameters");
    json initial;
    initial["Initial DDs"] = RepeatComponents(
        initial_input, "Initial DDs", element_count, "Initial conditions");
    initial["Initial DDs rates"] = RepeatComponents(
        initial_input, "Initial DDs rates", element_count, "Initial conditions");
    initial["Initial state variable"] = Repeated(
        RequireNumber(initial_input, "Initial state variable", "Initial conditions"),
        element_count);
    initial["Internal loads"] = RepeatComponents(
        initial_input, "Internal loads", element_count, "Initial conditions");
    model["Fault in-situ conditions"] = stress;
    model["Initial conditions"] = initial;
  } else {
    const std::vector<std::string> friction_element_fields = {
        "a-values", "b-values", "State evolution distances"};
    for (const std::string &field : friction_element_fields) {
      RejectField(friction_input, field, "Fault properties.Friction",
                  "must be set only in the element-wise data file.");
    }
    for (const std::string &field : {"Porosity", "Initial plastic porosity",
                                    "Void compressibility", "Permeability"}) {
      RejectField(hydraulic_input, field, "Fault properties.Hydraulic properties",
                  "must be set only in the element-wise data file.");
    }
    RejectField(fluid, "Fluid Compressibility", "Fluid properties",
                "must be set only in the element-wise data file.");
    RejectField(model_input, "Fault in-situ conditions", "Model parameters",
                "must be set only in the element-wise data file.");
    RejectField(model_input, "Initial conditions", "Model parameters",
                "must be set only in the element-wise data file.");
    fault["Initial hydraulic aperture"] = json::array({RequireNumber(
        hydraulic_input, "Initial hydraulic aperture",
        "Fault properties.Hydraulic properties")});

    const std::filesystem::path element_path = ResolvePath(
        RequireString(model_input, "Element-wise data file", "Model parameters"),
        input_file);
    const auto rows = ReadElementData(element_path);
    result.referenced_files.push_back(element_path);
    if (rows.size() != element_count) {
      InputError("Element-wise data file contains " + std::to_string(rows.size()) +
                 " rows, but the fault mesh contains " +
                 std::to_string(element_count) + " elements.");
    }
    std::set<long long> mesh_tags(mesh.element_tags.begin(), mesh.element_tags.end());
    for (const auto &entry : rows) {
      if (mesh_tags.count(entry.first) != 1) {
        InputError("Element-wise data contains Gmsh element " +
                   std::to_string(entry.first) +
                   ", which is not a fault element in the mesh.");
      }
    }
    friction["a-values"] =
        ValuesByElement(rows, mesh.element_tags, "a-values");
    friction["b-values"] =
        ValuesByElement(rows, mesh.element_tags, "b-values");
    friction["State evolution distances"] = ValuesByElement(
        rows, mesh.element_tags, "State evolution distances");
    fault["Friction"] = friction;
    fault["Porosity"] = ValuesByElement(rows, mesh.element_tags, "Porosity");
    fault["Initial plastic porosity"] =
        ValuesByElement(rows, mesh.element_tags, "Initial plastic porosity");
    fault["Void compressibility"] =
        ValuesByElement(rows, mesh.element_tags, "Void compressibility");
    permeability["Permeability"] =
        ValuesByElement(rows, mesh.element_tags, "Permeability");
    fault["Permeability"] = permeability;
    fluid["Fluid Compressibility"] =
        ValuesByElement(rows, mesh.element_tags, "Fluid Compressibility");

    json stress;
    stress["Type"] = "Element-wise";
    for (const std::string &component :
         {"Sxx", "Syy", "Szz", "Sxy", "Sxz", "Syz"}) {
      stress[component] = ValuesByElement(rows, mesh.element_tags, component);
    }
    json initial;
    initial["Initial DDs"] = InterleavedValuesByElement(
        rows, mesh.element_tags,
        {"Initial DDs 1", "Initial DDs 2", "Initial DDs 3"});
    initial["Initial DDs rates"] = InterleavedValuesByElement(
        rows, mesh.element_tags,
        {"Initial DDs rates 1", "Initial DDs rates 2", "Initial DDs rates 3"});
    initial["Initial state variable"] =
        ValuesByElement(rows, mesh.element_tags, "Initial state variable");
    initial["Internal loads"] = InterleavedValuesByElement(
        rows, mesh.element_tags,
        {"Internal loads 1", "Internal loads 2", "Internal loads 3"});
    model.erase("Element-wise data file");
    model["Fault in-situ conditions"] = stress;
    model["Initial conditions"] = initial;
  }

  model["Fault properties"] = fault;
  model["Fluid properties"] = fluid;
  result.input["Mesh"] = normalized_mesh;
  CanonicalizeHMatrixBackend(result.input["Solver parameters"]);
  result.input["Model parameters"] = model;
  if (result.input.count("Date") != 1) {
    result.input["Date"] = CurrentDate();
  }
  if (result.input.count("Program name") != 1) {
    result.input["Program name"] = "HydroMech3D";
  }
  return result;
}

}  // namespace EQSim

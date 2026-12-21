//
// Created by Federico Ciardo on 22.09.21. All rights reserved.
//

// Inclusion from the standard library
#include <fstream>
#include <iomanip>

// Inclusion from the project
#include "Fault/FrictionProperties.h"
#include "Fault/PermeabilityProperties.h"

#include "Fluid/Injection.h"
#include "Output/JsonFile.h"

namespace EQSim {

namespace {

#ifdef USE_NETCDF
arma::vec ExtractInterleavedComponent(const arma::vec &values,
                                      const arma::uword component) {
  const arma::uword stride = 3;
  arma::vec extracted(values.n_elem / stride, arma::fill::zeros);
  for (arma::uword i = 0; i < extracted.n_elem; ++i) {
    extracted[i] = values[stride * i + component];
  }
  return extracted;
}
#endif

}  // namespace

// Implementation of methods that export to Json/Ubjson file the current
// solution

/////////////////////////    BaseSolution     /////////////////////////

json Solution::createJsonObjectToExport() {
  json json_coord = json::array();
  for (arma::uword m = 0; m < mesh_.getNumberOfNodes(); ++m) {
    json_coord[m] = {mesh_.getCoordinates(m, 0), mesh_.getCoordinates(m, 1),
                     mesh_.getCoordinates(m, 2)};
  }
  //  connectivity, and dofs array
  const arma::uword nodes_per_element = mesh_.getNodesPerElement();
  json json_connectivity = json::array();
  for (arma::uword m = 0; m < mesh_.getNumberOfElts(); ++m) {
    json row = json::array();
    for (arma::uword j = 0; j < nodes_per_element; ++j) {
      row.push_back(mesh_.getNodesConnettivity(m, j));
    }
    json_connectivity[m] = row;
  }

  json json_source_elt1 = json::array();
  auto source_elt1 = injection_.getSourceElement1();
  json_source_elt1[0] = source_elt1;

  json json_mass_rates = json::array();
  auto mass_rates = injection_.getMassRatesSourceElem();
  for (arma::uword I = 0; I < mass_rates.n_elem; ++I) {
    json_mass_rates[I] = mass_rates[I];
  }

  json json_const_pressure = json::array();
  auto const_pressures = injection_.getConstantPressuresSourceElem();
  for (arma::uword I = 0; I < const_pressures.n_elem; ++I) {
    json_const_pressure[I] = const_pressures[I];
  }
  json json_max_pressure = injection_.hasMaxPressure()
                               ? json(injection_.getMaxPressure())
                               : json(nullptr);

  json json_pressure = json::array();
  json json_poroelastic_pressure = json::array();
  json json_pressure_o = json::array();

  for (arma::uword m = 0; m < mesh_.getNumberOfElts(); ++m) {
    json_pressure[m] = pressure_[m];
    json_poroelastic_pressure[m] = poroelastic_pressure_[m];
    json_pressure_o[m] = pressure_o_[m];
  }

  json j_mesh = {{"Interpolation order", mesh_.getInterpolationOrder()},
                 {"Problem", mesh_.getProblemTag()},
                 {"Kernel domain", mesh_.getKernelDomainTag()},
                 {"Node coordinates", json_coord},
                 {"Connectivity Nodes", json_connectivity},
                 // Backward-compatible key retained for older post-processing.
                 {"Connectivity", json_connectivity}};

  json j_obj = {{"Current Time", current_time_},
                {"Time step", time_step_},
                {"Mesh", j_mesh},
                {"Source element 1", json_source_elt1},
                {"Mass rate", json_mass_rates},
                {"Constant pressure", json_const_pressure},
                {"Constant overpressure", json_const_pressure},
                {"max_p", json_max_pressure},
                {"Pressure", json_pressure},
                {"Poroelastic pressure", json_poroelastic_pressure},
                {"Initial_Pressure", json_pressure_o}};

  return j_obj;
};

void Solution::exportBaseSolutionToJson(json &j_obj_to_export,
                                        std::string &filename) {
  WriteJsonFile(filename + ".json", j_obj_to_export);
};

void Solution::exportBaseSolutionToUBJson(json &j_obj_to_export,
                                          std::string &filename) {
  // Move to ubjson object
  std::vector<std::uint8_t> j_ubjson_obj = json::to_ubjson(j_obj_to_export);
  // write prettified binary file
  std::ofstream output;
  output.open(filename + std::string{".ubj"}, std::ios::out | std::ios::binary);
  output.write((char *)&j_ubjson_obj[0],
               j_ubjson_obj.size() * sizeof(j_ubjson_obj[0]));
  output.close();
};

// Implementation of methods that export to Json/Ubjson file the current
// solution object

/////////////////////////    RK45 Solution     /////////////////////////

json SolutionRK45::createJsonObjectToExport(bool &export_background_stresses) {
  json json_source_elt1 = json::array();
  arma::uword source_elt1 = injection_.getSourceElement1();
  json_source_elt1 = source_elt1;

  json json_mass_rates = json::array();
  auto mass_rates = injection_.getMassRatesSourceElem();
  for (arma::uword I = 0; I < mass_rates.n_elem; ++I) {
    json_mass_rates[I] = mass_rates[I];
  }

  json json_const_pressure = json::array();
  auto const_pressures = injection_.getConstantPressuresSourceElem();
  for (arma::uword I = 0; I < const_pressures.n_elem; ++I) {
    json_const_pressure[I] = const_pressures[I];
  }
  json json_max_pressure = injection_.hasMaxPressure()
                               ? json(injection_.getMaxPressure())
                               : json(nullptr);

  json json_tau1 = json::array();
  json json_tau2 = json::array();
  json json_sigma_n = json::array();
  json json_slip1 = json::array();
  json json_slip2 = json::array();
  json json_slip_rate1 = json::array();
  json json_slip_rate2 = json::array();
  json json_opening = json::array();
  json json_cumul_incrm_opening = json::array();
  json json_pressure = json::array();
  json json_poroelastic_pressure = json::array();
  json json_off_fault_poroelastic_tau1 = json::array();
  json json_off_fault_poroelastic_tau2 = json::array();
  json json_off_fault_poroelastic_sigma_n = json::array();
  json json_state_variable = json::array();
  json json_plastic_fault_porosity = json::array();

  arma::uword Nelts = mesh_.getNumberOfElts();

  for (arma::uword m = 0; m < Nelts; ++m) {
    json_tau1[m] = total_tractions_[3 * m];
    json_tau2[m] = total_tractions_[3 * m + 1];
    json_sigma_n[m] = total_tractions_[3 * m + 2];
    json_slip1[m] = DDs_[3 * m];
    json_slip2[m] = DDs_[3 * m + 1];
    json_cumul_incrm_opening[m] = DDs_[3 * m + 2];
    json_opening[m] = fault_hydraulic_aperture_[m];
    json_slip_rate1[m] = DDs_rates_[3 * m];
    json_slip_rate2[m] = DDs_rates_[3 * m + 1];
    json_pressure[m] = pressure_[m];
    json_poroelastic_pressure[m] = poroelastic_pressure_[m];
    json_off_fault_poroelastic_tau1[m] =
        off_fault_poroelastic_tractions_[3 * m];
    json_off_fault_poroelastic_tau2[m] =
        off_fault_poroelastic_tractions_[3 * m + 1];
    json_off_fault_poroelastic_sigma_n[m] =
        off_fault_poroelastic_tractions_[3 * m + 2];
    json_state_variable[m] = state_variables_[m];
    json_plastic_fault_porosity[m] = plastic_fault_porosity_[m];
  }

  json j_mesh = {{"Interpolation order", mesh_.getInterpolationOrder()},
                 {"Problem", mesh_.getProblemTag()},
                 {"Kernel domain", mesh_.getKernelDomainTag()}};

  json j_obj = {{"Checkpoint version", 1},
                {"Number of elements", Nelts},
                {"Mesh", j_mesh},
                {"Current Time", current_time_},
                {"Time step", time_step_},
                {"Source element 1", json_source_elt1},
                {"Mass rate", json_mass_rates},
                {"Constant pressure", json_const_pressure},
                {"Constant overpressure", json_const_pressure},
                {"max_p", json_max_pressure},
                {"Tau1", json_tau1},
                {"Tau2", json_tau2},
                {"SigmaN", json_sigma_n},
                {"Slip1", json_slip1},
                {"Slip2", json_slip2},
                {"Opening", json_opening},
                {"Slip_Rate1", json_slip_rate1},
                {"Slip_Rate2", json_slip_rate2},
                {"Pressure", json_pressure},
                {"Poroelastic pressure", json_poroelastic_pressure},
                {"Off-fault poroelastic tau1",
                 json_off_fault_poroelastic_tau1},
                {"Off-fault poroelastic tau2",
                 json_off_fault_poroelastic_tau2},
                {"Off-fault poroelastic sigma_n",
                 json_off_fault_poroelastic_sigma_n},
                {"State variable", json_state_variable},
                {"Plastic fault porosity", json_plastic_fault_porosity},
                {"Cumul. increment of opening", json_cumul_incrm_opening}};

  return j_obj;
};

void SolutionRK45::exportToJson(json &j_obj_to_export, std::string &filename) {
  WriteJsonFile(filename + ".json", j_obj_to_export);
};

void SolutionRK45::exportToUBJson(json &j_obj_to_export,
                                  std::string &filename) {
  // Move to ubjson object
  std::vector<std::uint8_t> j_ubjson_obj = json::to_ubjson(j_obj_to_export);
  // write pdrettified binary file
  std::ofstream output;
  output.open(filename + std::string{".ubj"}, std::ios::out | std::ios::binary);
  output.write((char *)&j_ubjson_obj[0],
               j_ubjson_obj.size() * sizeof(j_ubjson_obj[0]));
  output.close();
};


#ifdef USE_NETCDF

void SolutionRK45::initializeNetCDF(const std::string &filename) {
    try {
        // Create a new NetCDF file
        dataFile = std::make_unique<netCDF::NcFile>(filename + ".nc", netCDF::NcFile::newFile);
        // Define dimensions
        timeDim = dataFile->addDim("time");
        eltDim = dataFile->addDim("eltDim", mesh_.getNumberOfElts());
        // Check if dimensions are valid
        if (timeDim.isNull() || eltDim.isNull()) {
            throw netCDF::exceptions::NcException("Dimension creation failed", __FILE__, __LINE__);
        }

        // Define variables
        timeVar = dataFile->addVar("time", netCDF::ncDouble, timeDim);
        timeStepVar = dataFile->addVar("timeStep", netCDF::ncDouble, timeDim);
        cumulIncrmOpeningVar = dataFile->addVar("cumulIncrementOfOpening", netCDF::ncDouble, {timeDim, eltDim});
        openingVar = dataFile->addVar("opening", netCDF::ncDouble, {timeDim, eltDim});
        plasticFaultPorosityVar = dataFile->addVar("plasticFaultPorosity", netCDF::ncDouble, {timeDim, eltDim});
        pressureVar = dataFile->addVar("pressure", netCDF::ncDouble, {timeDim, eltDim});
        poroelasticPressureVar = dataFile->addVar("poroelasticPressure", netCDF::ncDouble, {timeDim, eltDim});
        offFaultPoroelasticTau1Var = dataFile->addVar("offFaultPoroelasticTau1", netCDF::ncDouble, {timeDim, eltDim});
        offFaultPoroelasticTau2Var = dataFile->addVar("offFaultPoroelasticTau2", netCDF::ncDouble, {timeDim, eltDim});
        offFaultPoroelasticSigmaNVar = dataFile->addVar("offFaultPoroelasticSigmaN", netCDF::ncDouble, {timeDim, eltDim});
        sigmaNVar = dataFile->addVar("sigmaN", netCDF::ncDouble, {timeDim, eltDim});
        slip1Var = dataFile->addVar("slip1", netCDF::ncDouble, {timeDim, eltDim});
        slip2Var = dataFile->addVar("slip2", netCDF::ncDouble, {timeDim, eltDim});
        slipRate1Var = dataFile->addVar("slipRate1", netCDF::ncDouble, {timeDim, eltDim});
        slipRate2Var = dataFile->addVar("slipRate2", netCDF::ncDouble, {timeDim, eltDim});
        stateVariableVar = dataFile->addVar("stateVariable", netCDF::ncDouble, {timeDim, eltDim});
        tau1Var = dataFile->addVar("tau1", netCDF::ncDouble, {timeDim, eltDim});
        tau2Var = dataFile->addVar("tau2", netCDF::ncDouble, {timeDim, eltDim});

        // Check if variables are valid
        if (timeVar.isNull() || timeStepVar.isNull() || cumulIncrmOpeningVar.isNull() || openingVar.isNull() ||
            plasticFaultPorosityVar.isNull() || pressureVar.isNull() || poroelasticPressureVar.isNull() ||
            offFaultPoroelasticTau1Var.isNull() || offFaultPoroelasticTau2Var.isNull() ||
            offFaultPoroelasticSigmaNVar.isNull() ||
            sigmaNVar.isNull() || slip1Var.isNull() || slip2Var.isNull() || slipRate1Var.isNull() ||
            slipRate2Var.isNull() || stateVariableVar.isNull() || tau1Var.isNull() || tau2Var.isNull()) {
            throw netCDF::exceptions::NcException("Variable creation failed", __FILE__, __LINE__);
        }

        // Debugging output
        std::cout << "NetCDF file created successfully under: "<< filename << std::endl;
        std::cout << "Dimensions and variables created successfully." << std::endl;
        dataFile->sync();

    } catch (netCDF::exceptions::NcException& e) {
        throw std::runtime_error(std::string("NetCDF error: ") + e.what());
    }
}


void SolutionRK45::exportBaseSolutionToNetCDF(double current_time) {
    try {
        if (!dataFile || dataFile->isNull()) {
            throw netCDF::exceptions::NcException("NetCDF file handle is not initialized", __FILE__, __LINE__);
        }
        size_t t = timeDim.getSize();
        std::vector<size_t> start { t, 0 };      // record t, element 0
        std::vector<size_t> count { 1, mesh_.getNumberOfElts() };      // 1 time‐step × N elements
        const arma::vec cumul_incrm_opening = ExtractInterleavedComponent(DDs_, 2);
        const arma::vec sigma_n = ExtractInterleavedComponent(total_tractions_, 2);
        const arma::vec slip1 = ExtractInterleavedComponent(DDs_, 0);
        const arma::vec slip2 = ExtractInterleavedComponent(DDs_, 1);
        const arma::vec slip_rate1 = ExtractInterleavedComponent(DDs_rates_, 0);
        const arma::vec slip_rate2 = ExtractInterleavedComponent(DDs_rates_, 1);
        const arma::vec tau1 = ExtractInterleavedComponent(total_tractions_, 0);
        const arma::vec tau2 = ExtractInterleavedComponent(total_tractions_, 1);
        const arma::vec off_fault_poroelastic_tau1 =
            ExtractInterleavedComponent(off_fault_poroelastic_tractions_, 0);
        const arma::vec off_fault_poroelastic_tau2 =
            ExtractInterleavedComponent(off_fault_poroelastic_tractions_, 1);
        const arma::vec off_fault_poroelastic_sigma_n =
            ExtractInterleavedComponent(off_fault_poroelastic_tractions_, 2);

        // Write data to variables for the current time step
        timeVar.putVar({t}, &current_time);
        timeStepVar.putVar({t}, &time_step_);
        cumulIncrmOpeningVar .putVar(start, count, cumul_incrm_opening.memptr());
        openingVar           .putVar(start, count, fault_hydraulic_aperture_.memptr());
        plasticFaultPorosityVar .putVar(start, count, plastic_fault_porosity_.memptr());
        pressureVar          .putVar(start, count, pressure_.memptr());
        poroelasticPressureVar .putVar(start, count, poroelastic_pressure_.memptr());
        offFaultPoroelasticTau1Var .putVar(start, count, off_fault_poroelastic_tau1.memptr());
        offFaultPoroelasticTau2Var .putVar(start, count, off_fault_poroelastic_tau2.memptr());
        offFaultPoroelasticSigmaNVar .putVar(start, count, off_fault_poroelastic_sigma_n.memptr());
        sigmaNVar            .putVar(start, count, sigma_n.memptr());
        slip1Var             .putVar(start, count, slip1.memptr());
        slip2Var             .putVar(start, count, slip2.memptr());
        slipRate1Var         .putVar(start, count, slip_rate1.memptr());
        slipRate2Var         .putVar(start, count, slip_rate2.memptr());
        stateVariableVar     .putVar(start, count, state_variables_.memptr());
        tau1Var              .putVar(start, count, tau1.memptr());
        tau2Var              .putVar(start, count, tau2.memptr());
        dataFile->sync();
    } catch (netCDF::exceptions::NcException& e) {
        throw std::runtime_error(std::string("NetCDF error: ") + e.what());
    }
}
void SolutionRK45::closeNetCDF(){
    dataFile->close();
    dataFile.reset();
    std::cout<<"All output saved to netcdf file, file closed"<<std::endl;
}
#endif // USE_NETCDF

}  // namespace EQSim

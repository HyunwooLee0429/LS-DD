// Run ZERO's Cut-and-Play on an instance written by tools/zero_convert.py.
//
//   zero_ipg <instance.txt> <out.json> [--lcp mip|minlp|path] [--obj feas|lin|quad]
//            [--tl seconds] [--threads k] [--devtol eps] [--cuts -1|0|1|2] [--save-zero prefix]
//
// Instance text format (all numbers whitespace separated), players MAXIMISE
//   c_p.x_p + sum_{k!=p} x_k^T Q[p][k] x_p  s.t.  A_p x_p <= b_p, lb <= x_p <= ub, x_p integer:
//   n
//   per player p: m_p r_p ; c_p (m_p) ; C_p (m_p x sum_{k!=p} m_k, row-major) ;
//                 A_p (r_p x m_p, row-major) ; b_p (r_p) ; lb (m_p) ; ub (m_p)
// where C_p = [Q[p][k]^T]_{k!=p} in player order.  ZERO minimises, so c and C are negated here.
// With --save-zero, ZERO's native instance (<prefix>.json + one IP_Param file per player) is
// written as well, so the same instance also runs with ZERO's own IPGShell.
#include <zero.h>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>

static const char *statusName(ZEROStatus s) {
  switch (s) {
  case ZEROStatus::NashEqNotFound: return "NashEqNotFound";
  case ZEROStatus::NashEqFound: return "NashEqFound";
  case ZEROStatus::Solved: return "Solved";
  case ZEROStatus::NotSolved: return "NotSolved";
  case ZEROStatus::TimeLimit: return "TimeLimit";
  case ZEROStatus::Numerical: return "Numerical";
  default: return "Uninitialized";
  }
}

int main(int argc, char **argv) {
  if (argc < 3) {
	 std::cerr << "usage: zero_ipg instance.txt out.json [options]\n";
	 return 2;
  }
  std::string inst = argv[1], out = argv[2], lcp = "mip", obj = "feas", savePrefix;
  double      tl = -1, devtol = 3e-4;
  int         threads = 1, cuts = 0;
  for (int i = 3; i + 1 < argc; i += 2) {
	 std::string k = argv[i], v = argv[i + 1];
	 if (k == "--lcp") lcp = v;
	 else if (k == "--obj") obj = v;
	 else if (k == "--tl") tl = std::stod(v);
	 else if (k == "--threads") threads = std::stoi(v);
	 else if (k == "--devtol") devtol = std::stod(v);
	 else if (k == "--cuts") cuts = std::stoi(v);
	 else if (k == "--save-zero") savePrefix = v;
	 else { std::cerr << "unknown option " << k << "\n"; return 2; }
  }
  loguru::g_stderr_verbosity = -1;
  std::ifstream in(inst);
  unsigned int  n;
  in >> n;
  std::vector<unsigned int> m(n), r(n);
  std::vector<arma::vec>    c(n), b(n), lb(n), ub(n);
  std::vector<arma::mat>    C(n), A(n);
  for (unsigned int p = 0; p < n; ++p) {
	 in >> m[p] >> r[p];
	 c[p].set_size(m[p]);
	 for (auto &v : c[p]) in >> v;
	 std::string tag;
	 in >> tag; // "C" followed by its column count
	 unsigned int ncols;
	 in >> ncols;
	 C[p].set_size(m[p], ncols);
	 for (unsigned int i = 0; i < m[p]; ++i)
		for (unsigned int j = 0; j < ncols; ++j) in >> C[p](i, j);
	 A[p].set_size(r[p], m[p]);
	 for (unsigned int i = 0; i < r[p]; ++i)
		for (unsigned int j = 0; j < m[p]; ++j) in >> A[p](i, j);
	 b[p].set_size(r[p]);
	 for (auto &v : b[p]) in >> v;
	 lb[p].set_size(m[p]);
	 for (auto &v : lb[p]) in >> v;
	 ub[p].set_size(m[p]);
	 for (auto &v : ub[p]) in >> v;
	 if (!in) { std::cerr << "parse error at player " << p << "\n"; return 2; }
  }
  GRBEnv env;
  env.set(GRB_IntParam_OutputFlag, 0);
  Models::IPG::IPGInstance I;
  for (unsigned int p = 0; p < n; ++p) {
	 arma::vec      ints(m[p]);
	 VariableBounds bounds;
	 for (unsigned int j = 0; j < m[p]; ++j) {
		ints(j) = j;
		bounds.push_back({lb[p](j), ub[p](j)});
	 }
	 arma::vec         d(C[p].n_cols, arma::fill::zeros);
	 MathOpt::IP_Param ip(arma::sp_mat(-C[p]), arma::sp_mat(A[p]), b[p], -c[p], d, ints, bounds, &env);
	 std::string       f = savePrefix.empty() ? out + ".player" + std::to_string(p) + ".tmp"
													  : savePrefix + "_player" + std::to_string(p);
	 I.addIPParam(ip, f);
  }
  if (!savePrefix.empty()) I.save(savePrefix);
  Models::IPG::IPG G(&env, I);
  G.finalize();
  G.setNumThreads(threads);
  if (tl > 0) G.setTimeLimit(tl);
  G.setDeviationTolerance(devtol);
  G.setAlgorithm(Data::IPG::Algorithms::CutAndPlay);
  G.setCutsAggressiveness(cuts < 0    ? Data::IPG::CutsAggressiveness::NotEvenTry
								  : cuts == 0 ? Data::IPG::CutsAggressiveness::NoThanks
								  : cuts == 1 ? Data::IPG::CutsAggressiveness::KeepItCool
												  : Data::IPG::CutsAggressiveness::Truculent);
  G.setLCPAlgorithm(lcp == "path"    ? Data::LCP::Algorithms::PATH
						  : lcp == "minlp" ? Data::LCP::Algorithms::MINLP
												 : Data::LCP::Algorithms::MIP);
  G.setGameObjective(obj == "lin"    ? Data::IPG::Objectives::Linear
							: obj == "quad" ? Data::IPG::Objectives::Quadratic
												 : Data::IPG::Objectives::Feasibility);
  auto        t0 = std::chrono::high_resolution_clock::now();
  std::string err;
  try {
	 G.findNashEq();
  } catch (ZEROException &e) {
	 err = std::string(e.what()) + " -- " + e.more();
  } catch (std::exception &e) {
	 err = e.what();
  }
  double wall =
		std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
  auto          st = G.getStatistics();
  std::ofstream o(out);
  o << std::setprecision(17) << "{\n \"status\": \"" << statusName(st.Status.get()) << "\",\n"
	 << " \"error\": \"" << err << "\",\n \"wall\": " << wall
	 << ",\n \"zero_wallclock\": " << st.WallClockTime.get()
	 << ",\n \"iterations\": " << st.NumIterations.get() << ",\n \"pure\": "
	 << (st.PureNashEquilibrium.get() ? "true" : "false")
	 << ",\n \"social_welfare_zero\": " << G.getSocialWelfare() << ",\n \"x\": [";
  auto X = G.getX();
  for (unsigned int p = 0; p < X.size(); ++p) {
	 o << (p ? ", " : "") << "[";
	 for (unsigned int j = 0; j < X[p].n_elem; ++j) o << (j ? ", " : "") << X[p](j);
	 o << "]";
  }
  o << "]\n}\n";
  if (savePrefix.empty())
	 for (unsigned int p = 0; p < n; ++p)
		std::remove((out + ".player" + std::to_string(p) + ".tmp").c_str());
  return 0;
}

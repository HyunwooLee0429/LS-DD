"""Let ZERO read the license of PATH from the environment variable PATH_LICENSE_STRING.

    python3 set_path_license.py <ZERO source folder>

Run it once, after zero.patch. If the variable is not set, ZERO uses its own built-in string as before."""
import pathlib, re, sys

f = pathlib.Path(sys.argv[1]) / "src" / "solvers" / "PathSolver.cpp"
text = f.read_bytes().decode("utf-8")
if 'getenv("PATH_LICENSE_STRING")' in text:
    sys.exit("already done")
new, k = re.subn(r'  License_SetString\(\s*("[^"]*")\);',
                 lambda m: '  if (const char *lic = std::getenv("PATH_LICENSE_STRING"))\n'
                           '\t License_SetString(lic);\n'
                           '  else\n'
                           '\t License_SetString(\n'
                           '\t\t  ' + m.group(1) + ');', text)
if k != 1:
    sys.exit(f"expected one call of License_SetString, found {k}")
f.write_bytes(new.encode("utf-8"))
print("done")

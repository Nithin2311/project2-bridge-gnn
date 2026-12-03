"""Write report/macros.tex from outputs/artifacts (see bridgegnn.report_macros)."""
from bridgegnn.report_macros import main

# Entry point for the run_all.sh label macros, which runs after collect because the macros read outputs/artifacts.
if __name__ == "__main__":
    main()

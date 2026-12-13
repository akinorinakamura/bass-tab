"""config.json の test_command を実行する（CIワークフローから使う）。"""
import sys

import lib

if __name__ == "__main__":
    result = lib.run_tests()
    print(result.tail)
    sys.exit(0 if result.passed in (True, None) else 1)

INPUT_FILE = "xml/index.xml"
OUTPUT_FILE = "api/index.rst"
INDEX_TITLE = "C++ API Reference"

FRAME_DIR_LIST = {
    "../../subprojects/doxyrest/frame/common",
    "../../subprojects/doxyrest/frame/cfamily"
}

LANGUAGE = "cpp"
ESCAPE_ASTERISKS = true
ESCAPE_TRAILING_UNDERSCORES = true
-- Doxygen absolute-value bars (|dL|, |L||L^T|) are reST substitutions.
ESCAPE_PIPES = true

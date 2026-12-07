from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import wesl
from wesl.testing import run_test_cpu

if TYPE_CHECKING:
    from pathlib import Path

HOST_SYMBOLS = ["const cap: i32", "fn load_filter(index: i32) -> f32"]


@pytest.mark.parametrize(
    ("mangler", "strip", "name"),
    [
        pytest.param(wesl.ManglerKind.Escape, True, "library_total", id="escape"),
        pytest.param(wesl.ManglerKind.None_, False, "total", id="none_unstripped"),
    ],
)
def test_host_symbols_stay_unmangled_and_leave_the_output(
    *, mangler: wesl.ManglerKind, strip: bool, name: str, tmp_path: Path
) -> None:
    (tmp_path / "package.wesl").write_text(
        "import host::{cap, load_filter};\n"
        "public fn total() -> f32 {\n"
        "    var sum = 0.0;\n"
        "    for (var index = 0; index < cap; index++) { sum += load_filter(index); }\n"
        "    return sum;\n"
        "}\n",
        encoding="utf-8",
    )
    compiler = wesl.Compiler(
        options=wesl.CompileOptions(mangler=mangler, strip=strip),
        dependencies={"library": tmp_path},
        host_symbols=HOST_SYMBOLS,
    )
    result = compiler.compile_source(
        "import library::total; @compute @workgroup_size(1) fn main() { _ = total(); }"
    )
    assert result.modules == ("package::main", "host", "library")
    assert f"_ = {name}();" in result.wgsl
    assert "index < cap;" in result.wgsl
    assert "sum += load_filter(index);" in result.wgsl
    assert "override" not in result.wgsl
    assert "fn load_filter" not in result.wgsl


@pytest.mark.parametrize(
    ("source", "host_symbols", "error", "message"),
    [
        pytest.param(
            "import host::capacity; fn main() -> i32 { return capacity; }",
            HOST_SYMBOLS,
            wesl.CompileError,
            "module `host` has no declaration `capacity`",
            id="misspelled_import",
        ),
        pytest.param(
            "fn main() -> i32 { return cap; }",
            HOST_SYMBOLS,
            wesl.CompileError,
            "cannot find declaration of `cap`",
            id="no_import",
        ),
        pytest.param(
            "import host::cap; fn main() -> i32 { return cap + bad; }",
            HOST_SYMBOLS,
            wesl.CompileError,
            "cannot find declaration of `bad`",
            id="free_name_in_an_operand",
        ),
        pytest.param(
            "import host::load_filter; fn main() -> f32 { return load_filter(1, 2); }",
            HOST_SYMBOLS,
            wesl.CompileError,
            "incorrect number of arguments to `load_filter`, expected `1`, got `2`",
            id="argument_count",
        ),
        pytest.param(
            "import host::load_filter;\n"
            "fn main() -> f32 { return 1.0 + load_filter(1, 2); }",
            HOST_SYMBOLS,
            wesl.CompileError,
            "incorrect number of arguments to `load_filter`, expected `1`, got `2`",
            id="argument_count_in_an_operand",
        ),
        pytest.param(
            "fn g(x: i32) -> i32 { return x; }\n"
            "fn main() -> i32 { return 1 + g(1, 2); }",
            HOST_SYMBOLS,
            wesl.CompileError,
            "incorrect number of arguments to `g`, expected `1`, got `2`",
            id="argument_count_of_a_module_function_in_an_operand",
        ),
        pytest.param(
            "fn main() -> i32 { let a = 1; return 1 + a(2); }",
            HOST_SYMBOLS,
            wesl.CompileError,
            "`a` is not callable",
            id="call_of_a_local_in_an_operand",
        ),
        pytest.param(
            "import host::cap; const cap = 2; fn main() -> i32 { return cap; }",
            HOST_SYMBOLS,
            wesl.CompileError,
            "duplicate declaration of `cap`",
            id="collision",
        ),
        pytest.param(
            "fn main() {}",
            ["const cap: i32 = 3"],
            ValueError,
            'host symbol "const cap: i32 = 3" is neither a constant',
            id="value",
        ),
        pytest.param(
            "fn main() {}",
            ["fn load_filter(index: i32) -> f32 { return 1.0; }"],
            ValueError,
            "is neither a constant",
            id="body",
        ),
        pytest.param(
            "fn main() {}",
            ["var<private> cap: i32"],
            ValueError,
            "is neither a constant",
            id="variable",
        ),
        pytest.param(
            "fn main() {}",
            ["const cap: i32", "fn cap()"],
            ValueError,
            "host symbol `cap` is declared more than once",
            id="duplicate",
        ),
        pytest.param(
            "fn main() {}",
            "const cap: i32",
            TypeError,
            "host_symbols must be a sequence of declarations",
            id="string",
        ),
    ],
)
def test_host_symbols_report_undeclared_and_invalid_names(
    source: str,
    host_symbols: list[str] | str,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        wesl.compile_source(source, keep=["main"], host_symbols=host_symbols)


def test_a_host_module_supplies_values_for_tests(tmp_path: Path) -> None:
    (tmp_path / "package.wesl").write_text(
        "import host::{cap, load_filter};\n"
        "public fn total() -> f32 {\n"
        "    var sum = 0.0;\n"
        "    for (var index = 0; index < cap; index++) { sum += load_filter(index); }\n"
        "    return sum;\n"
        "}\n",
        encoding="utf-8",
    )
    compiler = wesl.Compiler(
        modules={
            "host": (
                "const cap: i32 = 3;\n"
                "fn load_filter(index: i32) -> f32 { return f32(index) + 0.5; }\n"
            ),
        },
        dependencies={"library": tmp_path},
        host_symbols=HOST_SYMBOLS,
    )
    run_test_cpu(
        compiler,
        "total_sums_the_filter",
        source=(
            "import library::total;\n"
            "import wgsl_test::expectNear;\n"
            "@test fn total_sums_the_filter() { expectNear(total(), 4.5); }\n"
        ),
    )
    result = compiler.compile_source(
        "import library::total; fn main() -> f32 { return total(); }", keep=["main"]
    )
    assert "const cap: i32 = 3;" in result.wgsl
    assert "fn load_filter(index: i32) -> f32 {" in result.wgsl


def test_a_module_may_declare_the_names_of_the_nested_call_check() -> None:
    source = (
        "fn g(x: i32) -> i32 { return x; }\n"
        "fn main() -> i32 { return 1 + g(1); }\n"
        "fn wesl_py_nested_calls_1() {}\n"
    )
    result = wesl.compile_source(source, keep=["main", "wesl_py_nested_calls_1"])
    assert "fn wesl_py_nested_calls_1() {" in result.wgsl
    with pytest.raises(wesl.CompileError, match="incorrect number of arguments to `g`"):
        wesl.compile_source(source.replace("g(1)", "g(1, 2)"), keep=["main"])

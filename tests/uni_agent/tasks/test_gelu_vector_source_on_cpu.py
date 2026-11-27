import pytest

from examples.ascendc_operator.vector_build import validate


def test_generate_typed_gelu():
    source = """AscendC::Muls(t0,x,0.70710678f,n);
AscendC::Erf(t1,t0,n);
AscendC::Adds(t2,t1,1.0f,n);
AscendC::Mul(t3,x,t2,n);
AscendC::Muls(y,t3,0.5f,n);"""
    compiled = validate(source)
    assert compiled.count("AscendC::PipeBarrier<PIPE_V>()") == 5
    assert "AscendC::Erf(t1, t0, erfWorkspace.Get<uint8_t>(), n)" in compiled


@pytest.mark.parametrize("source", [
    "AscendC::Erf(y,y,n);",
    "AscendC::Adds(x,x,1,n);",
    "AscendC::Muls(y,t1,0.5,n);",
    "AscendC::Muls(y,x,1e999,n);",
    "AscendC::Muls(y,x,1.0,n+1);",
    "AscendC::Muls(y,x,1.0,n);\nreturn;",
    "AscendC::Muls(t1,x,0.5,n);",
])
def test_reject_out_of_contract_source(source):
    with pytest.raises(ValueError):
        validate(source)

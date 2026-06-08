import os
import sys
sys.path.append(os.path.abspath("c:\\Users\\prabh\\.gemini\\antigravity\\scratch\\adaptive-rag"))
from config import primary_llm
from pydantic import BaseModel, Field

class TestModel(BaseModel):
    score: str = Field(description="yes or no")

print("Testing direct invoke...")
try:
    res = primary_llm.invoke("Say hello")
    print("Direct invoke success:", res.content)
except Exception as e:
    print("Direct invoke failed:", e)

print("Testing structured output...")
try:
    structured_llm = primary_llm.with_structured_output(TestModel)
    res2 = structured_llm.invoke("Say 'yes' and nothing else.")
    print("Structured invoke success:", res2)
except Exception as e:
    print("Structured invoke failed:", e)

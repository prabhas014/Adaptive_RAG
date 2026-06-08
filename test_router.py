import os
import sys
sys.path.append(os.path.abspath("c:\\Users\\prabh\\.gemini\\antigravity\\scratch\\adaptive-rag"))
from router import route_question
from state import GraphState

print("Calling route_question...")
result = route_question({"question": "What is an NDA?", "documents": [], "generation": "", "web_search": "", "loop_count": 0})
print("Result:", result)

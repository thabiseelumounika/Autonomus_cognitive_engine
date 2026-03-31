import os
from dotenv import load_dotenv
from utils import get_llm, safe_print
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

def evaluate_report():
    report_path = "final_report.md"
    if not os.path.exists(report_path):
        safe_print(f"❌ Error: {report_path} not found. Run the agent first.")
        return

    with open(report_path, "r", encoding="utf-8") as f:
        report_content = f.read()

    safe_print("⚖️ LLM-as-a-Judge: Evaluating final report quality...")

    # Use a high-quality model for judging if available, else default
    judge_llm = get_llm(temperature=0)

    template = """You are an expert AI Research Evaluator. Your goal is to assess the quality of an Autonomous Research Report.

    Required Evaluation Criteria (Score 1-5 for each):
    - Accuracy: Is the information factually correct?
    - Completeness: Did it address all parts of the TODO list?
    - Structure: Is the report professionally formatted?

    Report Content:
    {report}

    Provide your evaluation strictly in the following format:
    
    --- LLM REVIEW SCORES ---
    Accuracy: [Score]/5
    Completeness: [Score]/5
    Structure: [Score]/5

    Accuracy: [Brief explanation]
    Completeness: [Brief explanation]
    Structure: [Brief explanation]

    Final Verdict: [Concise final summary]
    Overall Score: [Percentage]%
    """

    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | judge_llm | StrOutputParser()
    
    evaluation = chain.invoke({"report": report_content})
    
    # Programmatic Score Calculation
    import re
    scores = re.findall(r"(?:Accuracy|Completeness|Structure):\s*([\d.]+)/5", evaluation)
    if len(scores) >= 3:
        try:
            numeric_scores = [float(s) for s in scores[:3]]
            total_score = sum(numeric_scores)
            percentage = (total_score / 15) * 100
            
            # Ensure the percentage shown in the final output is the calculated one if they differ
            if f"Overall Score: {percentage:.1f}%" not in evaluation:
                evaluation = re.sub(r"Overall Score:.*", f"Overall Score: {percentage:.1f}%", evaluation)
        except Exception as e:
            safe_print(f"⚠️ Warning: Could not calculate programmatic score: {e}")

    safe_print("\n--- Milestone 4 Evaluation Results ---\n")
    safe_print(evaluation)
    
    with open("evaluation_results.txt", "w", encoding="utf-8") as f:
        f.write(evaluation)
    safe_print(f"\n📁 Evaluation report saved to: evaluation_results.txt")

if __name__ == "__main__":
    evaluate_report()

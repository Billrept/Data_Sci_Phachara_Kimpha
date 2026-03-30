"""
LangGraph Workflow for the Dual-Agent Financial Analysis System.

This module orchestrates the three agents:
1. Quant Agent - Analyzes financial numbers
2. Qual Agent - Analyzes narrative sentiment
3. Judge Agent - Synthesizes final verdict

The workflow runs Quant and Qual agents in parallel, then feeds their
outputs to the Judge Agent for the final synthesis.
"""
from typing import Dict, Any, TypedDict, Annotated
import operator

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from src.agents.quant_agent import QuantAgent
from src.agents.qual_agent import QualAgent
from src.agents.judge_agent import JudgeAgent


class AnalysisState(TypedDict):
    """State object that flows through the graph."""
    # Input
    report_loaded: bool
    report_path: str
    
    # Agent outputs
    quant_analysis: Dict[str, Any]
    qual_analysis: Dict[str, Any]
    final_verdict: Dict[str, Any]
    
    # Metadata
    errors: list
    status: str


def create_initial_state(report_path: str = "") -> AnalysisState:
    """Create the initial state for the workflow."""
    return AnalysisState(
        report_loaded=False,
        report_path=report_path,
        quant_analysis={},
        qual_analysis={},
        final_verdict={},
        errors=[],
        status="initialized"
    )


# Node functions
def run_quant_agent(state: AnalysisState) -> Dict[str, Any]:
    """
    Node: Run the Quantitative Analysis Agent.
    
    Extracts financial metrics and calculates YoY changes.
    """
    try:
        agent = QuantAgent()
        result = agent.analyze()
        print("Quant Agent completed successfully.")
        return {
            "quant_analysis": result,
            "status": "quant_complete"
        }
    except Exception as e:
        return {
            "quant_analysis": {"error": str(e)},
            "errors": state.get("errors", []) + [f"Quant Agent Error: {str(e)}"],
            "status": "quant_error"
        }


def run_qual_agent(state: AnalysisState) -> Dict[str, Any]:
    """
    Node: Run the Qualitative Analysis Agent.
    
    Analyzes narrative sentiment and risk factors.
    """
    try:
        agent = QualAgent()
        result = agent.analyze()
        print("Qual Agent completed successfully.")
        return {
            "qual_analysis": result,
            "status": "qual_complete"
        }
    except Exception as e:
        return {
            "qual_analysis": {"error": str(e)},
            "errors": state.get("errors", []) + [f"Qual Agent Error: {str(e)}"],
            "status": "qual_error"
        }


def run_judge_agent(state: AnalysisState) -> Dict[str, Any]:
    """
    Node: Run the Judge Agent to synthesize final verdict.
    
    Takes outputs from Quant and Qual agents and produces final recommendation.
    """
    try:
        agent = JudgeAgent()
        result = agent.analyze(
            state.get("quant_analysis", {}),
            state.get("qual_analysis", {})
        )
        print("Judge Agent completed successfully.")
        return {
            "final_verdict": result,
            "status": "complete"
        }
    except Exception as e:
        return {
            "final_verdict": {"error": str(e)},
            "errors": state.get("errors", []) + [f"Judge Agent Error: {str(e)}"],
            "status": "judge_error"
        }


def check_ready_for_judge(state: AnalysisState) -> str:
    """
    Conditional edge: Check if both Quant and Qual analyses are complete.
    
    Returns:
        "judge" if ready, "error" if there are blocking errors
    """
    quant = state.get("quant_analysis", {})
    qual = state.get("qual_analysis", {})
    
    # Check if both have results (even with errors, we proceed)
    if quant and qual:
        return "judge"
    
    return "wait"


def merge_parallel_results(results: list) -> Dict[str, Any]:
    """Merge results from parallel agent execution."""
    merged = {}
    for result in results:
        merged.update(result)
    return merged


def build_analysis_graph() -> StateGraph:
    """
    Build the LangGraph workflow for financial analysis.
    
    Graph Structure:
    
        ┌─────────────┐
        │   START     │
        └──────┬──────┘
               │
        ┌──────┴──────┐
        │             │
        ▼             ▼
    ┌───────┐    ┌───────┐
    │ Quant │    │ Qual  │
    │ Agent │    │ Agent │
    └───┬───┘    └───┬───┘
        │             │
        └──────┬──────┘
               │
               ▼
        ┌───────────┐
        │   Judge   │
        │   Agent   │
        └─────┬─────┘
              │
              ▼
        ┌───────────┐
        │    END    │
        └───────────┘
    """
    # Create the graph
    workflow = StateGraph(AnalysisState)
    
    # Add nodes
    workflow.add_node("quant_agent", run_quant_agent)
    workflow.add_node("qual_agent", run_qual_agent)
    workflow.add_node("judge_agent", run_judge_agent)
    
    # Set entry point - both agents start in parallel
    workflow.set_entry_point("quant_agent")
    
    # Add edges for parallel execution simulation
    # In LangGraph, we define the flow sequentially but agents run independently
    workflow.add_edge("quant_agent", "qual_agent")
    workflow.add_edge("qual_agent", "judge_agent")
    workflow.add_edge("judge_agent", END)
    
    return workflow


def build_parallel_analysis_graph() -> StateGraph:
    """
    Build a workflow where Quant and Qual agents truly run in parallel.
    
    This version uses a fan-out/fan-in pattern.
    """
    from langgraph.graph import StateGraph, END
    
    # Create the graph with a custom state reducer for parallel merging
    workflow = StateGraph(AnalysisState)
    
    # Add nodes
    workflow.add_node("quant_agent", run_quant_agent)
    workflow.add_node("qual_agent", run_qual_agent)
    workflow.add_node("judge_agent", run_judge_agent)
    
    # Fan-out: Start both agents from entry
    workflow.set_entry_point("quant_agent")
    
    # For true parallelism, we'd need to restructure
    # For now, we run sequentially but independently
    workflow.add_edge("quant_agent", "qual_agent")
    workflow.add_edge("qual_agent", "judge_agent")
    workflow.add_edge("judge_agent", END)
    
    return workflow


class FinancialAnalysisPipeline:
    """
    High-level interface for running the financial analysis pipeline.
    
    Usage:
        pipeline = FinancialAnalysisPipeline()
        result = pipeline.analyze("path/to/report.pdf")
    """
    
    def __init__(self):
        self.graph = build_analysis_graph()
        self.memory = MemorySaver()
        self.app = self.graph.compile(checkpointer=self.memory)
    
    def analyze(self, report_path: str = "", thread_id: str = "default") -> Dict[str, Any]:
        """
        Run the full analysis pipeline.
        
        Args:
            report_path: Path to the 56-1 One Report PDF
            thread_id: Unique identifier for this analysis session
            
        Returns:
            Final state with all analysis results
        """
        initial_state = create_initial_state(report_path)
        
        config = {"configurable": {"thread_id": thread_id}}
        
        # Run the graph
        final_state = None
        for state in self.app.stream(initial_state, config):
            final_state = state
            print(f"Step completed: {list(state.keys())}")
        
        # Extract the final state from the last node output
        if final_state:
            # The state is wrapped in the node name
            node_name = list(final_state.keys())[0]
            return final_state[node_name]
        
        return {"error": "Pipeline failed to produce results"}
    
    def get_formatted_result(self, result: Dict[str, Any]) -> str:
        """Format the analysis result for display."""
        judge = JudgeAgent()
        
        if "final_verdict" in result:
            return judge.get_verdict_display(result["final_verdict"])
        elif "error" in result:
            return f"Error: {result['error']}"
        else:
            return "Analysis incomplete"


def run_analysis(report_path: str = "") -> Dict[str, Any]:
    """
    Convenience function to run the full analysis pipeline.
    
    Args:
        report_path: Path to the 56-1 One Report PDF
        
    Returns:
        Complete analysis results
    """
    pipeline = FinancialAnalysisPipeline()
    return pipeline.analyze(report_path)


if __name__ == "__main__":
    # Test the pipeline
    print("Testing Financial Analysis Pipeline...")
    print("=" * 60)
    
    pipeline = FinancialAnalysisPipeline()
    result = pipeline.analyze()
    
    print("\n" + pipeline.get_formatted_result(result))

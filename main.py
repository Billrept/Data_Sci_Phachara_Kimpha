#!/usr/bin/env python3
"""
56-1 One Report Analyzer - Main Entry Point

A Dual-Agent AI System for analyzing Thai financial reports (56-1 One Report).

Usage:
    # Run the Streamlit web interface
    streamlit run app.py
    
    # Run analysis from command line
    python main.py analyze path/to/report.pdf
    
    # Just ingest a report
    python main.py ingest path/to/report.pdf
"""
import argparse
import json
import sys
from pathlib import Path

from src.ingestion.pdf_loader import SmartPDFLoader
from src.ingestion.vector_store import FinancialVectorStore
from src.tools.retrieval_tools import set_vector_store
from src.agents.quant_agent import QuantAgent
from src.agents.qual_agent import QualAgent
from src.agents.judge_agent import JudgeAgent


def ingest_report(pdf_path: str, verbose: bool = True) -> FinancialVectorStore:
    """
    Ingest a PDF report into the vector store.
    
    Args:
        pdf_path: Path to the 56-1 One Report PDF
        verbose: Print progress messages
        
    Returns:
        The initialized vector store
    """
    if verbose:
        print(f"📄 Loading PDF: {pdf_path}")
    
    # Load and analyze PDF
    loader = SmartPDFLoader(pdf_path)
    summary = loader.get_summary()
    
    if verbose:
        print(f"   Found {summary['total_relevant_pages']} relevant pages")
        print(f"   Categories: {summary['page_categories']}")
    
    # Split into chunks
    financial_docs, narrative_docs = loader.load_and_split()
    
    if verbose:
        print(f"   Financial chunks: {len(financial_docs)}")
        print(f"   Narrative chunks: {len(narrative_docs)}")
    
    # Create and populate vector store
    if verbose:
        print("\n📊 Creating vector store...")
    
    vector_store = FinancialVectorStore()
    vector_store.clear_all()  # Start fresh
    
    vector_store.add_financial_documents(financial_docs)
    vector_store.add_narrative_documents(narrative_docs)
    
    # Set as global store for tools
    set_vector_store(vector_store)
    
    if verbose:
        stats = vector_store.get_stats()
        print(f"   Indexed: {stats['financial_count']} financial, {stats['narrative_count']} narrative")
        print("✅ Report ingested successfully!")
    
    return vector_store


def run_analysis(verbose: bool = True) -> dict:
    """
    Run the full multi-agent analysis.
    
    Args:
        verbose: Print progress messages
        
    Returns:
        Dictionary with all analysis results
    """
    results = {}
    
    # Run Quant Agent
    if verbose:
        print("\n🔢 Running Quant Agent (The Accountant)...")
    
    quant_agent = QuantAgent()
    results["quant"] = quant_agent.analyze()
    
    if verbose:
        print(f"   Result: {quant_agent.get_summary(results['quant'])}")
    
    # Run Qual Agent
    if verbose:
        print("\n📝 Running Qual Agent (The Risk Analyst)...")
    
    qual_agent = QualAgent()
    results["qual"] = qual_agent.analyze()
    
    if verbose:
        print(f"   Result: {qual_agent.get_summary(results['qual'])}")
    
    # Run Judge Agent
    if verbose:
        print("\n⚖️ Running Judge Agent (The Manager)...")
    
    judge_agent = JudgeAgent()
    results["verdict"] = judge_agent.analyze(results["quant"], results["qual"])
    
    if verbose:
        print("\n" + "=" * 60)
        print(judge_agent.get_verdict_display(results["verdict"]))
    
    return results


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="56-1 One Report Analyzer - Dual-Agent AI System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze a report
  python main.py analyze report.pdf
  
  # Just ingest without analysis
  python main.py ingest report.pdf
  
  # Output as JSON
  python main.py analyze report.pdf --json
  
  # Run Streamlit UI
  streamlit run app.py
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Analyze command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze a 56-1 One Report")
    analyze_parser.add_argument("pdf_path", help="Path to the PDF report")
    analyze_parser.add_argument("--json", action="store_true", help="Output as JSON")
    analyze_parser.add_argument("--output", "-o", help="Save results to file")
    
    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest a report without analysis")
    ingest_parser.add_argument("pdf_path", help="Path to the PDF report")
    
    # Demo command
    demo_parser = subparsers.add_parser("demo", help="Run with demo data")
    
    args = parser.parse_args()
    
    if args.command == "analyze":
        # Validate file exists
        if not Path(args.pdf_path).exists():
            print(f"❌ Error: File not found: {args.pdf_path}")
            sys.exit(1)
        
        # Ingest the report
        ingest_report(args.pdf_path, verbose=not args.json)
        
        # Run analysis
        results = run_analysis(verbose=not args.json)
        
        # Output
        if args.json:
            print(json.dumps(results, indent=2, default=str))
        
        if args.output:
            with open(args.output, "w") as f:
                json.dump(results, f, indent=2, default=str)
            print(f"\n📁 Results saved to: {args.output}")
    
    elif args.command == "ingest":
        if not Path(args.pdf_path).exists():
            print(f"❌ Error: File not found: {args.pdf_path}")
            sys.exit(1)
        
        ingest_report(args.pdf_path)
    
    elif args.command == "demo":
        print("🎭 Running demo with mock data...")
        print("=" * 60)
        
        # Create mock results
        mock_quant = {
            "revenue": {
                "current_year": {"value": 150000, "year": "2024", "unit": "million THB"},
                "previous_year": {"value": 130000, "year": "2023", "unit": "million THB"},
                "growth_percent": 15.4,
                "sentiment": "positive"
            },
            "net_profit": {
                "current_year": {"value": 12000, "year": "2024", "unit": "million THB"},
                "previous_year": {"value": 11000, "year": "2023", "unit": "million THB"},
                "growth_percent": 9.1,
                "sentiment": "neutral"
            },
            "debt_to_equity": {
                "current_year": {"value": 0.85, "year": "2024"},
                "previous_year": {"value": 0.92, "year": "2023"},
                "sentiment": "positive"
            },
            "overall_financial_health": "positive",
            "confidence": "high",
            "notes": "Strong revenue growth with improving leverage ratios."
        }
        
        mock_qual = {
            "ceo_message": {
                "tone": "optimistic",
                "key_themes": ["Digital transformation", "Market expansion", "Sustainability"],
                "notable_quotes": ["We delivered record-breaking results", "Positioned for continued growth"]
            },
            "business_outlook": {
                "tone": "positive",
                "growth_signals": ["New market entry in Q2", "R&D investment increase"],
                "warning_signals": ["Currency fluctuation risks"]
            },
            "risk_factors": {
                "severity": "medium",
                "key_risks": ["Competition", "Regulatory changes", "Supply chain"],
                "management_response": "confident"
            },
            "overall_sentiment": "positive",
            "confidence_in_management": "high",
            "red_flags": [],
            "notes": "Management tone aligns with positive financial performance."
        }
        
        # Run Judge Agent with mock data
        judge = JudgeAgent()
        verdict = judge.analyze(mock_quant, mock_qual)
        
        print("\n📊 Mock Quant Analysis:")
        print(f"   Revenue Growth: +{mock_quant['revenue']['growth_percent']}%")
        print(f"   Net Profit Growth: +{mock_quant['net_profit']['growth_percent']}%")
        print(f"   Overall: {mock_quant['overall_financial_health'].upper()}")
        
        print("\n📝 Mock Qual Analysis:")
        print(f"   CEO Tone: {mock_qual['ceo_message']['tone'].upper()}")
        print(f"   Risk Level: {mock_qual['risk_factors']['severity'].upper()}")
        print(f"   Overall: {mock_qual['overall_sentiment'].upper()}")
        
        print("\n" + judge.get_verdict_display(verdict))
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

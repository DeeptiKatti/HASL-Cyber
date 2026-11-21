# main.py
from simulator import SystemSimulator
from graphs import generate_evaluation_plots

def main():
    print("="*50)
    print("HASL FRAMEWORK: STANDALONE RUNTIME TRIAL")
    print("="*50)
    
    # Simulating 30 epochs for testing framework metrics stability
    sim = SystemSimulator(epochs=30)
    sim.run_simulation()
    
    print("\nProcessing saved CSV log metrics for plotting...")
    generate_evaluation_plots()
    print("="*50)
    print("WEEK 2 TASK TRIAL COMPLETED.")
    print("="*50)

if __name__ == "__main__":
    main()
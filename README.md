# TravelOpsEnv

Enterprise-grade Reinforcement Learning (RL) environment for a evaluating and training Level 2 Customer Support Agents. 

TravelOpsEnv is designed as a robust mock environment for AI agents, specifically built to handle multi-turn interactions, tool resilience testing, and complex logic resolution. It is perfect for hackathons and advanced agentic testing (such as PPO/DPO pipelines).

---
___
## Key Features

- **Complex Customer Support Scenarios:** Simulate real-world travel support operations, including handling flight delays, fetching booking details, and processing refunds.
- **Tool Resilience & Chaos Testing:** Built-in mock REST API unreliability (e.g., 20% chance of a `503 Payment Gateway Timeout` during refunds) to evaluate an agent's retry logic and error handling capabilities.
- **Pagination Traps:** Evaluates an agent's ability to navigate through paginated database results (e.g., finding the correct booking out of several records).
- **RAG Hybrid Reasoning:** Incorporates hidden rules and policy documents that an agent must retrieve via a mock search to correctly resolve edge cases (e.g., overriding basic economy rules for flights delayed > 3 hours).
- **Deterministic Trajectory Grading:** Robust grader logic sweeps the action history to compute scores based on multi-objective goals (handling 503s, using pagination cursors, checking policy docs).
- **Dense Reward Shaping:** Pre-configured reward signals for parsing tools, traversing pagination, successful queries, and gateway error penalties to facilitate RL training.

## Technology Stack

- **Language:** Python >= 3.10
- **Frameworks:** FastAPI, Uvicorn
- **AI / RL Tools:** OpenEnv Core, OpenAI, Reinforcement Learning (PPO/DPO)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/dharmeshsgupta/Travel_Ops_Env.git
   cd Travel_Ops_Env
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # On Windows
   .venv\Scripts\activate
   # On macOS/Linux
   source .venv/bin/activate
   ```

3. Install the dependencies:
   ```bash
   pip install -e .
   ```

## Usage

### Running the API Server

You can start the mock server using the built-in script (configured in `pyproject.toml`):

```bash
server
```
*(Or run `uvicorn server.app:app --reload` depending on your exact setup).*

### OpenEnv Evaluation

The project is configured to run with `openenv`. You can evaluate your agent against the scenarios defined in `openenv.yaml`:

- **Easy Triage:** Categorize customer intent.
- **Medium Refund:** Verify user identity, look up booking, check policy, and process a refund.
- **Hard Delayed Refund:** Handle complex delayed-flight refunds involving pagination, RAG policy retrieval, 503 retry handling, and communication.

Run the environment using the openenv CLI (if you have the openenv CLI configured):
```bash
openenv run travel_ops_env
```

## Environment Details

The `Action` space for the agent includes:
- `SEARCH_BOOKINGS`
- `FETCH_FLIGHT_STATUS`
- `PROCESS_REFUND`
- `SEARCH_POLICY_DOCS`
- `MODIFY_BOOKING`
- `SEND_REPLY`
- `END_EPISODE`

## License

This project is licensed under the MIT License.

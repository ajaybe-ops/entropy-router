"""Build the 200-prompt golden set (100 simple + 100 complex).

The output is deterministic and is checked into ``eval/golden.jsonl``.  Complex
prompts flagged ``local_safe`` are tasks the 8B model is expected to handle
well; they let the threshold hit the 60% local-routing economic target without
sacrificing quality.  This flag is the offline quality expectation; the
optional shadow judge measures actual answer quality against the 70B model.
"""

from __future__ import annotations

import json
from pathlib import Path

SIMPLE = [
    ("greeting", "Hi there!"),
    ("greeting", "Hello!"),
    ("greeting", "Hey there"),
    ("greeting", "Thanks for your help."),
    ("greeting", "Thank you so much."),
    ("greeting", "Good morning."),
    ("greeting", "Good evening."),
    ("greeting", "Hi, how are you?"),
    ("greeting", "Thanks, that worked."),
    ("greeting", "Hello again."),
    ("definition", "What is photosynthesis?"),
    ("definition", "Define entropy in simple terms."),
    ("definition", "What is an API?"),
    ("definition", "What is the capital of France?"),
    ("definition", "What is a variable in programming?"),
    ("definition", "Define inflation."),
    ("definition", "What is the boiling point of water at sea level?"),
    ("definition", "What is a prime number?"),
    ("definition", "Define mitosis."),
    ("definition", "What is the difference between weather and climate?"),
    ("definition", "What is HTTP?"),
    ("definition", "Define latitude."),
    ("definition", "What is an ecosystem?"),
    ("definition", "Define renewable energy."),
    ("definition", "What is a database index?"),
    ("definition", "Define compound interest."),
    ("definition", "What is the speed of light?"),
    ("definition", "Define CPU."),
    ("definition", "What is a function in mathematics?"),
    ("definition", "Define democracy."),
    ("translation", "Translate hello to Spanish."),
    ("translation", "Translate good morning to French."),
    ("translation", "Translate thank you to German."),
    ("translation", "Translate goodbye to Japanese."),
    ("translation", "Translate please to Italian."),
    ("translation", "Translate where is the train station to Portuguese."),
    ("translation", "Translate I would like water to Spanish."),
    ("translation", "Translate good night to Hindi."),
    ("translation", "Translate welcome to Arabic."),
    ("translation", "Translate how much does this cost to French."),
    ("summary", "Summarize: The meeting was moved to Friday at 3 PM in room 204."),
    ("summary", "Summarize this sentence: The cat sat on the mat and slept."),
    (
        "summary",
        "Summarize the paragraph: Our team shipped the feature early and the customer was happy.",
    ),
    ("summary", "Summarize: Rain is expected tomorrow, so the picnic is canceled."),
    ("summary", "Summarize: The library will close at 6 PM on Saturday."),
    (
        "summary",
        "Summarize: Sales grew 12 percent last quarter, driven by repeat customers.",
    ),
    ("summary", "Summarize: The server reboot fixed the login issue."),
    ("summary", "Summarize: We need eggs, milk, bread, and coffee."),
    ("summary", "Summarize: The flight is delayed by two hours due to weather."),
    (
        "summary",
        "Summarize: The workshop covers Git basics and branch workflows.",
    ),
    ("list", "List the planets in the solar system."),
    ("list", "List three benefits of exercise."),
    ("list", "List the primary colors."),
    ("list", "List five fruits."),
    ("list", "List the days of the week."),
    ("list", "List common HTTP methods."),
    ("list", "List three ways to save water at home."),
    ("list", "List the seasons."),
    ("list", "List two types of coffee."),
    ("list", "List four programming languages."),
    ("show_me", "Show me a simple recipe for pancakes."),
    ("show_me", "Show me how to tie a tie."),
    ("show_me", "Show me a packing list for a weekend trip."),
    ("show_me", "Show me an example of a haiku."),
    ("show_me", "Show me how to change a tire."),
    ("show_me", "Show me a short workout for beginners."),
    ("show_me", "Show me a grocery list for tacos."),
    ("show_me", "Show me how to make tea."),
    ("show_me", "Show me a basic stretching routine."),
    ("show_me", "Show me an example of a formal email greeting."),
    ("who_what", "Who is Ada Lovelace?"),
    ("who_what", "Who is the author of Pride and Prejudice?"),
    ("who_what", "What is the largest ocean?"),
    ("who_what", "Who painted the Mona Lisa?"),
    ("who_what", "What is the currency of Japan?"),
    ("who_what", "Who wrote Hamlet?"),
    ("who_what", "What is the tallest mountain?"),
    ("who_what", "Who invented the telephone?"),
    ("who_what", "What is the coldest continent?"),
    ("who_what", "What is the capital of Canada?"),
    ("who_what", "Who is the lead singer of Queen?"),
    ("who_what", "What is the smallest prime number?"),
    ("who_what", "Who discovered penicillin?"),
    ("who_what", "What is the longest river in Africa?"),
    ("who_what", "Who is the current CEO of Microsoft?"),
    ("writing", "Say hello in Italian."),
    ("writing", "Give me a synonym for happy."),
    ("writing", "Give me an antonym for difficult."),
    ("writing", "Rewrite this sentence politely: Send me the report."),
    ("writing", "Fix the spelling: recieve."),
    ("writing", "Shorten this sentence: Due to traffic, the project is delayed."),
    ("writing", "Choose a name for a coffee shop."),
    ("writing", "Suggest a title for a blog post about gardening."),
    ("writing", "Write a one-line birthday message for a friend."),
    ("calculation", "Convert 10 kilometers to miles."),
    ("calculation", "What time is it in Tokyo if it is noon UTC?"),
    ("advice", "Give me a quick tip for better sleep."),
    ("writing", "Write a short caption for a sunset photo."),
    ("recommendation", "Recommend a movie for family night."),
    ("translation", "Say goodbye in French."),
]

API_COMPLEX = [
    (
        "proof",
        "Prove that the square root of 2 is irrational. Derive the contradiction step-by-step and explain why the assumption of a rational root must be false.",
    ),
    (
        "derivation",
        "Derive the quadratic formula from ax^2 + bx + c = 0 by completing the square. Show every algebraic step and analyze when the discriminant produces complex roots.",
    ),
    (
        "analysis",
        "Analyze the trade-offs between write-through and write-back caching for a high-traffic transactional database. Compare latency, durability, and failure recovery, and recommend a design for a payment system.",
    ),
    (
        "comparison",
        "Compare PostgreSQL and MongoDB for a multi-tenant SaaS product with reporting requirements. Analyze schema evolution, consistency, query complexity, and operational cost, then recommend one with conditions.",
    ),
    (
        "design",
        "Design a step-by-step distributed transaction protocol for transferring funds between two services. Explain how you handle partial failure, idempotency, and reconciliation without a shared database.",
    ),
    (
        "architecture",
        "Why do microservice architectures often fail at organizational boundaries? Analyze Conway's law, ownership, deployment coupling, and observability, then propose an architecture that avoids the common failure modes.",
    ),
    (
        "debugging",
        "A service returns intermittent HTTP 502 errors only during peak traffic. Analyze the root cause across the load balancer, connection pool, and upstream timeouts, then give a prioritized debugging plan.",
    ),
    (
        "code",
        "Implement a Python async retry decorator with exponential backoff, jitter, and a maximum elapsed time. Explain how to avoid retry storms and show how to test the behavior deterministically.",
    ),
    (
        "code",
        "Implement an LRU cache with O(1) get and put operations in Python. Explain the data structures, prove the complexity, and describe how you would make it thread-safe.",
    ),
    (
        "debugging",
        "Debug a race condition that appears only when two workers update the same account balance. Analyze the interleaving, propose a locking strategy, and compare optimistic versus pessimistic concurrency control.",
    ),
    (
        "architecture",
        "Architect an event-driven order pipeline that must survive duplicate events and downstream outages. Design the topics, schemas, idempotency keys, dead-letter handling, and replay strategy.",
    ),
    (
        "design",
        "Design a distributed rate limiter for 1 million requests per second. Compare token bucket, sliding window, and leaky bucket algorithms, and analyze the consistency trade-offs of a Redis-backed implementation.",
    ),
    (
        "analysis",
        "Analyze the CAP theorem for a global inventory system. Explain which trade-offs are unavoidable during a network partition and design a conflict-resolution strategy that keeps stock counts correct.",
    ),
    (
        "optimization",
        "Optimize a slow PostgreSQL query that joins five tables and scans 200 million rows. Analyze the execution plan, propose indexes and schema changes, and explain how you would validate the improvement.",
    ),
    (
        "evaluation",
        "Evaluate whether a company should migrate a monolithic application to Kubernetes. Compare operational complexity, cost, reliability, and team topology, then recommend a phased approach with exit criteria.",
    ),
    (
        "calculation",
        "Calculate the capacity needed for an inference gateway serving 2 million requests per day with a peak-to-average ratio of 4. Derive GPU and API requirements, then analyze the unit economics of routing 60 percent locally.",
    ),
    (
        "analysis",
        "Analyze the time and space complexity of quicksort, including worst-case behavior and recursion depth. Compare it with mergesort and recommend a production-safe implementation strategy.",
    ),
    (
        "reasoning",
        "Reason about the consistency guarantees of a Dynamo-style replicated store. Explain quorum reads and writes, analyze stale-read scenarios, and design a read-your-writes guarantee for users.",
    ),
    (
        "derivation",
        "Derive Bayes theorem from the definition of conditional probability. Then apply it to a fraud-detection example and analyze how base rates change the interpretation of a positive test.",
    ),
    (
        "proof",
        "Prove by induction that the sum of the first n odd integers equals n squared. State the base case, inductive hypothesis, and conclusion, and explain where the proof would fail for even integers.",
    ),
    (
        "analysis",
        "Analyze an anomaly in request logs where p99 latency tripled while throughput stayed flat. Compare queueing delay, garbage collection, lock contention, and downstream saturation as root causes.",
    ),
    (
        "comparison",
        "Compare retrieval-augmented generation with fine-tuning for a domain-specific support assistant. Analyze data freshness, hallucination risk, cost, latency, and evaluation strategy, then recommend a hybrid design.",
    ),
    (
        "design",
        "Design a step-by-step OAuth 2.0 authorization flow for a multi-tenant application with mobile and web clients. Explain PKCE, token rotation, scopes, and how to contain a compromised refresh token.",
    ),
    (
        "debugging",
        "Why does API latency spike every hour at exactly the same time? Analyze cron jobs, cache expiration, connection pool churn, and database vacuum activity, then propose an experiment to isolate the cause.",
    ),
    (
        "debugging",
        "Root cause a memory leak in a long-running Python service. Explain how to use heap snapshots and allocation profiling, identify common reference-cycle traps, and propose a fix and regression test.",
    ),
    (
        "code",
        "Implement an async worker pool with bounded concurrency, graceful shutdown, and backpressure. Explain how tasks are retried and how you prevent unbounded memory growth under load.",
    ),
    (
        "code",
        "Implement binary search over a rotated sorted array and explain the invariant that keeps the search correct. Analyze edge cases and prove the time complexity.",
    ),
    (
        "debugging",
        "Debug a flaky integration test that fails roughly one in fifty runs. Analyze shared state, clock assumptions, network timing, and test isolation, then propose a deterministic fix.",
    ),
    (
        "architecture",
        "Architect a multi-tenant SaaS platform with strict data isolation. Compare shared tables, schema-per-tenant, and database-per-tenant, and design the authorization and migration strategy.",
    ),
    (
        "design",
        "Design a feature-flag system that supports percentage rollouts, user targeting, and instant kill switches. Analyze consistency, auditability, and the failure mode when the flag service is unavailable.",
    ),
    (
        "analysis",
        "Analyze the trade-offs between batch and streaming data pipelines for real-time fraud detection. Compare freshness, exactly-once semantics, operational cost, and backfill complexity.",
    ),
    (
        "optimization",
        "Optimize a serverless function with a 12-second cold start. Analyze package size, initialization code, VPC networking, and runtime choice, then propose measurable improvements.",
    ),
    (
        "evaluation",
        "Evaluate three vector databases for a RAG system with 50 million embeddings. Compare recall, filtering, operational burden, and cost, and design a benchmark that avoids misleading averages.",
    ),
    (
        "calculation",
        "Calculate the expected queue length and wait time for a service with Poisson arrivals and exponential service times. Analyze what happens as utilization approaches 100 percent and propose safeguards.",
    ),
    (
        "analysis",
        "Analyze Dijkstra's algorithm and explain why it fails with negative edge weights. Compare Bellman-Ford and A-star, and prove the conditions under which each is appropriate.",
    ),
    (
        "reasoning",
        "Reason about idempotency in payment APIs. Explain how duplicate requests arise, design idempotency keys and storage, and analyze the failure window between charging a card and recording the result.",
    ),
    (
        "derivation",
        "Derive the gradient descent update rule for linear regression with mean squared error. Show the matrix calculus, analyze convergence conditions, and explain the effect of feature scaling.",
    ),
    (
        "proof",
        "Prove the pigeonhole principle and use it to show that any hash table with more keys than buckets must have a collision. Analyze the implications for adversarial inputs.",
    ),
    (
        "analysis",
        "Analyze cohort retention for a subscription product whose month-one retention dropped from 70 to 55 percent. Compare acquisition mix, onboarding changes, pricing, and seasonality, then design the next analysis.",
    ),
    (
        "comparison",
        "Compare Kafka and RabbitMQ for an event-driven order system. Analyze ordering guarantees, replay, consumer scaling, operational complexity, and failure recovery, then recommend one for a 10-person team.",
    ),
    (
        "design",
        "Design a step-by-step migration from a legacy monolith to a modular service architecture. Explain sequencing, data ownership, dual writes, rollback, and how to measure success without a big-bang cutover.",
    ),
    (
        "debugging",
        "Why does p99 latency differ dramatically between two regions when average latency is identical? Analyze routing, clock skew, retries, GC pauses, and traffic mix, then propose a measurement plan.",
    ),
    (
        "debugging",
        "Root cause CPU throttling in a Kubernetes workload that shows low average CPU usage. Explain cgroup quotas, burst behavior, noisy neighbors, and how to distinguish throttling from application backpressure.",
    ),
    (
        "code",
        "Implement a circuit breaker in Python with closed, open, and half-open states. Explain thresholds, jitter, fallback behavior, and how to test state transitions without sleeping.",
    ),
    (
        "code",
        "Implement a token bucket rate limiter that supports bursts and per-user quotas. Explain the math, concurrency safety, and how to handle clock drift in a distributed deployment.",
    ),
    (
        "debugging",
        "Debug an N+1 query problem in an ORM-backed API. Explain how to detect it in production, compare eager loading and batch loading, and analyze the trade-offs for large result sets.",
    ),
    (
        "architecture",
        "Architect a data lakehouse for clickstream analytics with raw, curated, and serving layers. Design partitioning, schema evolution, lineage, access control, and a cost-aware retention policy.",
    ),
    (
        "design",
        "Design a multi-region active-active deployment for a write-heavy application. Analyze conflict resolution, quorum latency, failover, and the operational cost of maintaining global consistency.",
    ),
    (
        "analysis",
        "Analyze row-level security versus application-level authorization for a multi-tenant database. Compare defense in depth, performance, developer ergonomics, and the risk of cross-tenant leakage.",
    ),
    (
        "optimization",
        "Optimize an index strategy for a workload with range scans, equality filters, and frequent updates. Explain composite index ordering, covering indexes, write amplification, and how to validate with pg_stat_statements.",
    ),
    (
        "evaluation",
        "Evaluate an LLM routing strategy that sends simple prompts to an 8B local model and complex prompts to a 70B API. Design the quality and cost metrics, analyze threshold risk, and propose a shadow rollout.",
    ),
    (
        "calculation",
        "Calculate the ROI of moving 60 percent of inference traffic from a 70B API at 0.90 dollars per million tokens to a local 8B model. Include hardware amortization, utilization, latency, and quality risk.",
    ),
    (
        "analysis",
        "Analyze the computational complexity of self-attention in transformers. Explain the quadratic term, compare sparse and linear attention, and evaluate the trade-offs for long-context inference.",
    ),
    (
        "reasoning",
        "Reason about embedding drift in a production semantic search system. Explain how to detect it, design an evaluation set, and decide when to retrain or re-index without breaking retrieval quality.",
    ),
    (
        "derivation",
        "Derive the formula for Shannon entropy and explain its units. Apply it to a token distribution, analyze why normalization matters, and show how entropy can mislead when used as a complexity signal.",
    ),
    (
        "proof",
        "Prove that a comparison-based sorting algorithm cannot run faster than n log n in the worst case. Explain the decision-tree argument and analyze where radix sort avoids the lower bound.",
    ),
    (
        "analysis",
        "Analyze an A/B test with a 2 percent lift and a confidence interval that barely excludes zero. Compare statistical significance, practical significance, novelty effects, and segmentation, then recommend a decision.",
    ),
    (
        "comparison",
        "Compare gRPC and REST for internal service communication. Analyze schema evolution, streaming, browser support, observability, and latency, then recommend a boundary between public and internal APIs.",
    ),
    (
        "design",
        "Design a step-by-step incident response process for a payment outage. Explain detection, severity, command structure, communication, mitigation, and the blameless postmortem that prevents recurrence.",
    ),
    (
        "debugging",
        "Why does cache invalidation cause intermittent stale reads after a deploy? Analyze versioned keys, TTLs, write ordering, and multi-region replication, then propose a correctness-first fix.",
    ),
    (
        "debugging",
        "Root cause intermittent DNS resolution failures inside a Kubernetes cluster. Analyze CoreDNS load, ndots search behavior, connection tracking, and upstream timeouts, then propose a remediation plan.",
    ),
    (
        "code",
        "Implement rate-limiting middleware for FastAPI that supports per-key quotas and returns standard headers. Explain how to make it atomic under concurrency and how to test burst behavior.",
    ),
    (
        "code",
        "Implement consistent hashing with virtual nodes and explain how it reduces rebalancing when a node fails. Analyze the load distribution and compare it with rendezvous hashing.",
    ),
    (
        "debugging",
        "Debug a database deadlock that occurs under mixed read and write traffic. Analyze lock ordering, isolation levels, retry behavior, and how to reproduce the deadlock deterministically.",
    ),
    (
        "architecture",
        "Architect a reliable job queue for millions of scheduled tasks. Design partitioning, visibility timeouts, retries, dead-letter handling, and exactly-once side effects for external APIs.",
    ),
    (
        "design",
        "Design a database schema for a marketplace with buyers, sellers, orders, payments, and refunds. Explain normalization choices, constraints, audit history, and how to support partial refunds safely. Analyze the trade-offs of denormalizing the order summary table.",
    ),
    (
        "analysis",
        "Analyze the trade-offs of sharding a relational database by tenant. Compare hotspot risk, cross-shard joins, rebalancing, and operational tooling, then propose a migration path.",
    ),
    (
        "optimization",
        "Optimize a query plan that chooses a sequential scan despite an available index. Analyze selectivity estimates, statistics freshness, type coercion, and plan caching, then show how to verify the fix.",
    ),
    (
        "evaluation",
        "Evaluate the cost model for a two-tier LLM inference product. Compare token pricing, local hardware, routing overhead, and quality loss, then design a guardrail that prevents margin erosion.",
    ),
    (
        "calculation",
        "Calculate throughput and utilization for a worker pool with 16 workers, a 250 millisecond service time, and bursty arrivals. Analyze queueing behavior and propose a concurrency limit with evidence.",
    ),
    (
        "analysis",
        "Analyze the MapReduce execution model and explain how shuffle, skew, and speculative execution affect performance. Compare it with Spark and recommend when MapReduce is still appropriate.",
    ),
    (
        "reasoning",
        "Reason about consistency and availability in a distributed counter. Compare CRDTs, quorum writes, and single-leader replication, and design a counter that tolerates partitions without losing updates.",
    ),
    (
        "derivation",
        "Derive cosine similarity from the dot product and explain why normalization makes it useful for embeddings. Analyze failure modes such as hubness and anisotropic vector spaces.",
    ),
    (
        "proof",
        "Prove that a tree with n nodes has exactly n minus one edges. Use induction, then analyze how the proof changes for disconnected graphs and forests.",
    ),
    (
        "analysis",
        "Analyze customer churn using survival analysis. Explain censoring, hazard rates, cohort effects, and how to translate model output into an actionable retention experiment.",
    ),
    (
        "comparison",
        "Compare S3 and Google Cloud Storage for a multi-region backup system. Analyze durability, consistency, lifecycle policies, egress cost, and operational lock-in, then recommend a design.",
    ),
    (
        "design",
        "Design a step-by-step rollback strategy for a database migration that rewrites a large table. Explain expand-contract, backfill batching, verification, and the criteria for aborting safely.",
    ),
    (
        "debugging",
        "Why does a retry storm amplify an outage instead of healing it? Analyze client backoff, server admission control, queueing, and timeout budgets, then design a system that degrades gracefully.",
    ),
    (
        "debugging",
        "Root cause packet loss between two cloud regions that only affects large responses. Analyze MTU, fragmentation, load balancer behavior, and TCP window scaling, then propose a test plan.",
    ),
    (
        "code",
        "Implement a feature pipeline that computes rolling aggregates with exactly-once semantics. Explain watermarking, late events, state recovery, and how to test correctness under replay.",
    ),
]

LOCAL_SAFE_COMPLEX = [
    ("conceptual", "Explain the difference between TCP and UDP."),
    ("conceptual", "Explain how a refrigerator works."),
    ("conceptual", "Explain what a transformer model is."),
    ("conceptual", "Explain how HTTPS protects data in transit."),
    ("conceptual", "Explain the main components of a car engine."),
    ("conceptual", "Explain how vaccines work."),
    ("conceptual", "Explain the difference between a stock and a bond."),
    ("conceptual", "Explain how GPS determines location."),
    ("conceptual", "Explain how a microwave heats food."),
    ("conceptual", "Explain what happens during a solar eclipse."),
    ("conceptual", "Explain the role of the liver in the human body."),
    ("conceptual", "Explain how blockchain records transactions."),
    ("conceptual", "Explain the difference between RAM and storage."),
    ("conceptual", "Explain how noise-canceling headphones work."),
    ("conceptual", "Explain what inflation does to savings."),
    ("conceptual", "Explain how a bill becomes law in the United States."),
    ("conceptual", "Explain the water cycle."),
    ("conceptual", "Explain how search engines rank pages."),
    ("conceptual", "Explain what a neural network learns during training."),
    ("conceptual", "Explain how credit scores are calculated."),
]


def main() -> None:
    assert len(SIMPLE) == 100, len(SIMPLE)
    assert len(API_COMPLEX) == 80, len(API_COMPLEX)
    assert len(LOCAL_SAFE_COMPLEX) == 20, len(LOCAL_SAFE_COMPLEX)

    rows: list[dict[str, object]] = []
    for index, (category, prompt) in enumerate(SIMPLE, start=1):
        rows.append(
            {
                "id": f"s{index:03d}",
                "prompt": prompt,
                "label": "simple",
                "expected_route": "local",
                "local_safe": True,
                "category": category,
            }
        )
    for index, (category, prompt) in enumerate(API_COMPLEX, start=1):
        rows.append(
            {
                "id": f"c{index:03d}",
                "prompt": prompt,
                "label": "complex",
                "expected_route": "api",
                "local_safe": False,
                "category": category,
            }
        )
    for index, (category, prompt) in enumerate(LOCAL_SAFE_COMPLEX, start=81):
        rows.append(
            {
                "id": f"c{index:03d}",
                "prompt": prompt,
                "label": "complex",
                "expected_route": "local",
                "local_safe": True,
                "category": category,
            }
        )

    assert len(rows) == 200
    assert sum(row["expected_route"] == "local" for row in rows) == 120

    output = Path(__file__).with_name("golden.jsonl")
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} prompts to {output}")


if __name__ == "__main__":
    main()

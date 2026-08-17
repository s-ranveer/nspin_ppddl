% ---------------------------------------------------------------------------
% 1. DOMAIN DEFINITION
% ---------------------------------------------------------------------------
% Extract the universe of unique tokens from the Python-generated observations.
token(T) :- obs(_, _, T).

% ---------------------------------------------------------------------------
% 2. OBSERVED PRECEDENCE (The "Votes")
% ---------------------------------------------------------------------------
% Token A precedes Token B in run R if A's position (P1) is less than B's (P2).
precedes_in_run(R, A, B) :- obs(R, P1, A), obs(R, P2, B), P1 < P2.

% Calculate the weight of evidence: how many runs voted for A before B?
% We only care if the weight is strictly greater than 0.
weight(A, B, W) :- 
    token(A), token(B), A != B, 
    W = #count { R : precedes_in_run(R, A, B) }, 
    W > 0.

% ---------------------------------------------------------------------------
% 3. GENERATE A TOTAL ORDER
% ---------------------------------------------------------------------------
% For every pair of distinct tokens, the final sequence must put exactly 
% one before the other. (Creates a complete directed graph).
1 { seq(A, B); seq(B, A) } 1 :- token(A), token(B), A < B.

% Enforce Transitivity (Breaks cycles). 
% If A is before B, and B is before C, then A MUST be before C.
:- seq(A, B), seq(B, C), not seq(A, C).

% ---------------------------------------------------------------------------
% 4. OPTIMIZATION (Kemeny Rank Aggregation)
% ---------------------------------------------------------------------------
% We incur a "penalty" every time our final sequence (A before B) 
% contradicts an observed vote (where a run wanted B before A).
% The penalty is equal to the number of runs that voted against our choice.
#minimize { W,A,B : seq(A, B), weight(B, A, W) }.

% ---------------------------------------------------------------------------
% 5. OUTPUT FORMATTING
% ---------------------------------------------------------------------------
% Calculate the absolute 1-based index of each token in the final sequence.
% A token's position is 1 + the number of tokens that strictly precede it.
% (Fixed Syntax: Calculate the count first, then add 1)
final_position(T, P) :- token(T), C = #count { Other : seq(Other, T) }, P = C + 1.

% Only output the final positions so Python can parse them easily.
#show final_position/2.
% Clingo rules for aligning repeated predicate-grounding runs.
% The Python alignment script supplies the observations and consumes the
% optimized consensus mapping produced by these rules.

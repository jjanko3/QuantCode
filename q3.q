/Q3
input:read0 `:/home/jjanko/q/q3_input.txt

// Convert "#" characters to true values.
grid:{ "#"=x where (count each x) > 0 } input

// Keep positions where two entries d positions apart are both true.
pairApart:{[d;values] (d _ values)&neg[d]_values}

// Count squares of side length d.
countSquares:{[g;d]
  / First pair rows d apart, then pair their columns d apart.
  rowPairs:pairApart[d] g;
  sum sum each pairApart[d] each rowPairs
  }

solve:{[g]
  maximumSide:-1+count[g]&count first g;
  sum countSquares[g] each 1+til maximumSide
  }

solve1:solve grid

solve1


/ Q3 Part 2

input:read0 `:/home/jjanko/q/q3_input.txt

grid:{"#"=x where (count each x)>0} input

/ paired lookup: g[r i; c i] for each i
at:{[g;r;c] g[r]@'c}

/ Count squares with edge vectors (a,b) and (-b,a).
countRotated:{[g;a;b]
  h:count g;
  w:count first g;
  / every cell as the starting corner p
  r1:raze w#'til h;
  c1:raze h#enlist til w;
  / corners: p, p+(a,b), p+(a-b,a+b), p+(-b,a)
  r2:r1+a;    c2:c1+b;
  r3:r1+a-b;  c3:c1+a+b;
  r4:r1-b;    c4:c1+a;
  / keep starts where the square fits: top row r4, bottom row r2, right col c3
  i:where (r4>=0)&(r2<h)&(c3<w);
  sum at[g;r1 i;c1 i] & at[g;r2 i;c2 i] & at[g;r3 i;c3 i] & at[g;r4 i;c4 i]
  };

/ Edge vectors (a;b) with a>=1, b>=0, a+b<n: one per square, so no double counting.
solve2:{[g]
  n:count[g]&count first g;
  ab:raze {[n;a] a,'til n-a}[n] each 1+til n-1;
  sum countRotated[g] .' ab
  };

solve2 grid
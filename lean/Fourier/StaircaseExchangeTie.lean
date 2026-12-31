import Fourier.StaircaseExchangeRectangle
import Fourier.PrimaryPrefix

/-!
# The horizontal and vertical exceptional jobs

First isolate the portion ending with the two lists. An arbitrary
earlier filling stays in its own summand. The vertical job uses the
signed transpose on the suffix and includes the parity of the whole
stable exchange exactly once.
-/

noncomputable section
namespace Fourier.Staircase.Exchange
open Contents Young Young.Cut.Panel Young.SignedInduction Carrier.Circuit Strip
open Primary

variable {N n k v j s l : ℕ} {xs ys : List ℕ}

/-- The middle computation includes the active action and the pending bits.
Its interface fixes the endpoint fillers and the two adjacent words. -/
abbrev Center := ∀ {q n k : ℕ} {xs ys : List ℕ} {D : YoungDiagram}
  (V : Series (n+k) q), V.cut 0 = n → ∀ B : Shape (n+k), ∀ P : Plan (n+k),
    P.c = n+k → D.card = P.a → xs.sum = P.x → ys.sum = P.y →
      ℕ → ℕ → ℕ → (Tableau B → ℂ) → Label (n+k) → ℂ

def endBlock (F : Center) (V : Series (n+k) l) (start : V.cut 0 = n)
    (B : Shape (n+k)) (P : Plan (n+k)) (xs ys : List ℕ) (v j s : ℕ)
    (u : Tableau B → ℂ) (Y : Tableau B) :=
  if ok : P.c = n+k ∧ xs.sum = P.x ∧ ys.sum = P.y then
    let T := take Y (P.ab.trans (P.bc.trans P.fit))
    let w := anchor (V.D 0)
    unpack V B w (F V start B P ok.1 T.1.property ok.2.1 ok.2.2 v j s
      (fixEarlier (normalize T.2) u)) Y
  else 0

theorem endBlock_exact (V : Series (n+k) l) (start : V.cut 0 = n)
    {B : Shape (n+k)} {P : Plan (n+k)} (tip : B.val = V.D l)
    (neg : ∀ i < l, V.sign i = .vertical) (stop : s = ranks v)
    (cap : P.x+P.y ≤ v*j) (last : P.c = n+k)
    (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    {u : Tableau B → ℂ} (h : Chain (young B) .horizontal u P.a (xs ++ ys) P.c) :
    endBlock (@seeded) V start B P xs ys v j s u = young B P.perm u := by
  funext Y
  have lo := P.ab.trans (P.bc.trans P.fit)
  let T := take Y lo
  rw [endBlock,dif_pos ⟨last,hx,hy⟩]
  dsimp only
  rw [seed_returns V start B P last T.1.property hx hy neg stop cap (normalize T.2)
    (fix_based _ _) (h.fixed _ T.1.property.le),unpack_pack _ _ _ tip (anchor_unit _)]
  exact read_earlier P Y u lo

def sized (F : Center) (eq : n+k = N) (V : Series N l) (start : V.cut 0 = n)
    (B : Shape N) (P : Plan N) (xs ys : List ℕ) (v j s : ℕ) :
    (Tableau B → ℂ) → Tableau B → ℂ := by
  subst N
  exact endBlock F V start B P xs ys v j s

theorem sized_exact {B : Shape N} {P : Plan N}
    (eq : n+k = N) (V : Series N l) (start : V.cut 0 = n)
    (tip : B.val = V.D l) (neg : ∀ i < l, V.sign i = .vertical)
    (stop : s = ranks v) (cap : P.x+P.y ≤ v*j) (last : P.c = N)
    (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    {u : Tableau B → ℂ} (h : Chain (young B) .horizontal u P.a (xs ++ ys) P.c) :
    sized (@seeded) eq V start B P xs ys v j s u = young B P.perm u := by
  subst N
  exact endBlock_exact V start tip neg stop cap last hx hy h

def horizontal (F : Center) (B : Shape N) (P : Plan N) (xs ys : List ℕ)
    (v j s l : ℕ) (pos : 0 < l) :=
  let V := virtualSeries B l pos
  sized F (Nat.add_sub_of_le (cut_le V)) V rfl B P xs ys v j s

theorem horizontal_exact {B : Shape N} {P : Plan N}
    (pos : 0 < l) (stop : s = ranks v) (cap : P.x+P.y ≤ v*j)
    (last : P.c = N) (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    {u : Tableau B → ℂ} (h : Chain (young B) .horizontal u P.a (xs ++ ys) P.c) :
    horizontal (@seeded) B P xs ys v j s l pos u = young B P.perm u :=
  sized_exact _ _ _ (virtual_tip _ _) (virtual_neg _ _) stop cap last hx hy h

def terminal (F : Center) (B : Shape N) (P : Plan N) (xs ys : List ℕ)
    (v j s l : ℕ) (pos : 0 < l) (d : Orientation)
    (u : Tableau B → ℂ) : Tableau B → ℂ :=
  match d with
  | .horizontal => horizontal F B P xs ys v j s l pos u
  | .vertical =>
    (-1 : ℂ)^(P.x*P.y) • Gauge.forward P.a B
      (horizontal F (TransposeBranch.shape B) P xs ys v j s l pos (Gauge.backward P.a B u))

theorem terminal_exact {B : Shape N} {P : Plan N}
    (pos : 0 < l) (stop : s = ranks v) (cap : P.x+P.y ≤ v*j)
    (last : P.c = N) (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    {d : Orientation} {u : Tableau B → ℂ} (h : Chain (young B) d u P.a (xs ++ ys) P.c) :
    terminal (@seeded) B P xs ys v j s l pos d u = young B P.perm u := by
  cases d
  · rw [terminal,horizontal_exact pos stop cap last hx hy (h.transpose le_rfl),
      conjugate _ (Gauge.twist_plan B P le_rfl),Gauge.forward_backward,← Gauge.plan_sign,
      smul_smul,Gauge.sign_sq,one_smul]
  · exact horizontal_exact pos stop cap last hx hy h

def sliceTie (F : Center) (B : Shape (n+k)) (P : Plan (n+k)) (finish : P.c = n)
    (xs ys : List ℕ) (v j s l : ℕ) (pos : 0 < l) (d : Orientation)
    (u : Tableau B → ℂ) (T : Tableau B) :=
  let f := (Prefix.basis n k B).symm T
  terminal F f.1 (trimPlan P finish.le) xs ys v j s l pos d (slice f.2.1 u) f.2.2

theorem sliceTie_exact {B : Shape (n+k)} {P : Plan (n+k)} (finish : P.c = n)
    (pos : 0 < l) (stop : s = ranks v) (cap : P.x+P.y ≤ v*j)
    (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    {d : Orientation} {u : Tableau B → ℂ} (h : Chain (young B) d u P.a (xs ++ ys) P.c) :
    sliceTie (@seeded) B P finish xs ys v j s l pos d u = young B P.perm u := by
  funext T
  obtain ⟨⟨A,r,U⟩,rfl⟩ := (Prefix.basis n k B).surjective T
  rw [sliceTie,Equiv.symm_apply_apply]
  exact congrFun ((terminal_exact (P := trimPlan P finish.le) pos stop cap finish hx hy
    (h.slice r finish.le)).trans (slice_plan r P finish.le u).symm) U

def resized (F : Center) (eq : n+k = N) (B : Shape N) (P : Plan N) (finish : P.c = n)
    (xs ys : List ℕ) (v j s l : ℕ) (pos : 0 < l) (d : Orientation) :
    (Tableau B → ℂ) → Tableau B → ℂ := by
  subst N
  exact sliceTie F B P finish xs ys v j s l pos d

def virtualWith (F : Center) (B : Shape N) (v j s l : ℕ) (pos : 0 < l) : Tie B :=
  fun P xs ys d => resized F (Nat.add_sub_of_le P.fit) B P rfl xs ys v j s l pos d

def virtual (B : Shape N) (v j s l : ℕ) (pos : 0 < l) : Tie B :=
  virtualWith (@seeded) B v j s l pos

theorem virtual_exact (B : Shape N) (pos : 0 < l) (stop : s = ranks v) (j : ℕ) :
    ImplementsTie B (v*j) (virtual B v j s l pos) := by
  intro P xs ys d cap hx hy u h
  suffices ∀ {n k : ℕ} (eq : n+k = N) (finish : P.c = n),
      resized (@seeded) eq B P finish xs ys v j s l pos d u = young B P.perm u from
    this (Nat.add_sub_of_le P.fit) rfl
  intro n k eq finish
  subst N
  exact sliceTie_exact finish pos stop cap hx hy h

end Fourier.Staircase.Exchange

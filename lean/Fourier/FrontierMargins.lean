import Fourier.FrontierBasis

/-!
# The two active margins at a public swap

After setting aside future hits, the row and column have effective
lengths h and k. The left and right neighbors must have sizes R and
S with R + k = S + h. On the lower path the deficit in the row
length determines the exposed bit. On the upper path both lengths
are attained. This statement allows zero lengths and empty strips.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry

open Edge DiagramWindow Young.StripSeed
variable {a b : Frontier} {c : Cell} {cs : List Cell} {k : ℕ} {g : Geometry}

def rowSize (g : Geometry) (c : Cell) (T : BitTable cs) :=
  g.capacity (row c.1) - pending Prod.fst c.1 T

def colSize (g : Geometry) (c : Cell) (T : BitTable cs) :=
  g.capacity (col c.2) - pending Prod.snd c.2 T

structure Margin (g : Geometry) (c : Cell) (T : BitTable cs) (R S : YoungDiagram) : Prop where
  rowFits : pending Prod.fst c.1 T ≤ g.capacity (row c.1)
  colFits : pending Prod.snd c.2 T ≤ g.capacity (col c.2)
  balance : R.card + g.colSize c T = S.card + g.rowSize c T

def bit (R K : YoungDiagram) (h : ℕ) : Bool := decide (R.card+1 = K.card+h)

/-- Recover the table bit from the geometric size deficit. -/
theorem deficit {R K : YoungDiagram} {h : ℕ} {u : Bool}
    (eq : R.card + (if u then 1 else 0) = K.card+h) : bit R K h = u := by
  cases u <;> simp [bit] at eq ⊢ <;> omega

theorem valley_deficit {R S : YoungDiagram} {h : ℕ} {s : Strip.Orientation}
    (K : SignedValley s R S h) :
    R.card + (if bit R K.val h then 1 else 0) = K.val.card + h := by
  have := K.property.2.2
  simp only [bit, decide_eq_true_eq]
  split <;> omega

/-- Facts equivalent to the two old links after separating the current hit. -/
theorem input_iff (opp : g.sign (row c.1) = dualSign (g.sign (col c.2)))
    (fresh : c ∉ cs) (T : BitTable (c :: cs)) (R K S : YoungDiagram) :
    (g.Link T (row c.1) R K ∧ g.Link T (col c.2) K S) ↔
    g.Margin c (expose fresh T).2 R S ∧
    Valid (dualSign (g.sign (col c.2))) K R ∧ Valid (g.sign (col c.2)) K S ∧
    R.card + (if (expose fresh T).1 then 1 else 0) =
      K.card + g.rowSize c (expose fresh T).2 := by
  simp only [Link, hits, opp, pending_step Prod.fst c.1 fresh T, pending_step Prod.snd c.2 fresh T,
    true_and, rowSize]
  constructor
  · rintro ⟨⟨v,hr⟩,w,hc⟩
    have kr := size_le v.le
    have ks := size_le w.le
    refine ⟨⟨by omega,by omega,?_⟩,v,w,by omega⟩
    unfold colSize rowSize
    omega
  · rintro ⟨⟨rf,cf,bal⟩,v,w,he⟩
    unfold colSize rowSize at bal
    exact ⟨⟨v,by omega⟩,w,by omega⟩

theorem output_iff (opp : g.sign (row c.1) = dualSign (g.sign (col c.2)))
    (U : BitTable cs) (R T S : YoungDiagram) :
    (g.Link U (col c.2) R T ∧ g.Link U (row c.1) T S) ↔
    g.Margin c U R S ∧
    Valid (g.sign (col c.2)) R T ∧ Valid (dualSign (g.sign (col c.2))) S T ∧
    T.card = S.card + g.rowSize c U := by
  simp only [Link, hits, opp, rowSize]
  constructor
  · rintro ⟨⟨v,hc⟩,w,hr⟩
    have rt := size_le v.le
    have st := size_le w.le
    refine ⟨⟨by omega,by omega,?_⟩,v,w,by omega⟩
    unfold colSize rowSize
    omega
  · rintro ⟨⟨rf,cf,bal⟩,v,w,he⟩
    unfold colSize rowSize at bal
    exact ⟨⟨v,by omega⟩,w,by omega⟩


/-- Remove only the two link equations incident to the middle vertex. -/
structure Outside (g : Geometry) (a : Frontier) (k : ℕ)
    (U : BitTable cs) (F : ℕ → YoungDiagram) : Prop where
  start : F 0 = g.left
  finish : ∀ i, a.length ≤ i → F i = g.right
  other : ∀ i e, i ≠ k → i ≠ k+1 → a[i]? = some e → g.Link U e (F i) (F (i+1))

variable {U : BitTable cs} {F : ℕ → YoungDiagram}

theorem Cut.outside (x : g.Cut a cs) (k : ℕ) : g.Outside a k x.bits x.shape :=
  ⟨x.start,x.finish,fun i e _ _ => x.link i e⟩

def Outside.fill (o : g.Outside a k U F) {e f : Edge}
    (first : a[k]? = some e) (second : a[k+1]? = some f)
    (links : g.Link U e (F k) (F (k+1)) ∧ g.Link U f (F (k+1)) (F (k+2))) :
    g.Cut a cs where
  bits := U
  shape := F
  start := o.start
  finish := o.finish
  link i d he := by
    by_cases h : i = k
    · subst i
      exact (Option.some.inj (first.symm.trans he)) ▸ links.1
    by_cases h' : i = k+1
    · subst i
      exact (Option.some.inj (second.symm.trans he)) ▸ links.2
    exact o.other i d h h' he

theorem Outside.update (o : g.Outside a k U F) (inside : k+1 < a.length) (X : YoungDiagram) :
    g.Outside a k U (Function.update F (k+1) X) := by
  refine ⟨by simpa using o.start, ?_, ?_⟩
  · intro i h
    rw [Function.update_of_ne (show i ≠ k+1 by omega)]
    exact o.finish i h
  · intro i e h h' he
    rw [Function.update_of_ne h', Function.update_of_ne (show i+1 ≠ k+1 by omega)]
    exact o.other i e h h' he

theorem outside_bits (step : SwapAt c a b k) (fresh : c ∉ cs) (T : BitTable (c :: cs)) :
    g.Outside a k T F ↔ g.Outside a k (expose fresh T).2 F := by
  have link (i : ℕ) (e : Edge) (h : i ≠ k) (h' : i ≠ k+1) (he : a[i]? = some e) :
      g.Link T e (F i) (F (i+1)) ↔ g.Link (expose fresh T).2 e (F i) (F (i+1)) := by
    obtain ⟨hr,hc⟩ := step.rest_edges i e h h' he
    have quiet := hits_quiet fresh T e hr hc
    cases e <;> simp only [Link,quiet]
  exact ⟨fun o => ⟨o.start,o.finish,fun i e h h' he =>
    (link i e h h' he).mp (o.other i e h h' he)⟩,
    fun o => ⟨o.start,o.finish,fun i e h h' he =>
      (link i e h h' he).mpr (o.other i e h h' he)⟩⟩

theorem outside_frontier (step : SwapAt c a b k) :
    g.Outside a k U F ↔ g.Outside b k U F := by
  constructor
  · intro o
    refine ⟨o.start,fun i h => o.finish i (step.length ▸ h),?_⟩
    intro i e h h' he
    exact o.other i e h h' ((step.rest i h h').trans he)
  · intro o
    refine ⟨o.start,fun i h => o.finish i (step.length.symm ▸ h),?_⟩
    intro i e h h' he
    exact o.other i e h h' ((step.rest i h h').symm.trans he)

/-- A spectator holds exactly the outer vertices and the remaining bits.
The missing position has the fixed filler value of the left endpoint. -/
structure Spectator (g : Geometry) (a : Frontier) (c : Cell) (cs : List Cell) (k : ℕ) where
  bits : BitTable cs
  shape : ℕ → YoungDiagram
  blank : shape (k+1) = g.left
  outside : g.Outside a k bits shape
  margin : g.Margin c bits (shape k) (shape (k+2))

@[ext] theorem Spectator.ext {x y : g.Spectator a c cs k}
    (tb : x.bits = y.bits) (sh : x.shape = y.shape) : x = y := by
  cases x
  cases y
  congr

end Fourier.RectangleSchedule.Geometry

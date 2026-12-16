import Fourier.SweepCircuit
import Mathlib.Data.List.Range

/-!
# Public traversal of an open run rectangle

Rows and columns have zero-based names. From the southwest the rows occur
in reverse order and the columns in forward order. The labels denote
public slots, including flat or inactive edges. A cut consists of a
shuffle of the edges and the set of unspent table entries.
-/

namespace Fourier.RectangleSchedule

inductive Edge
  | row (i : ℕ)
  | col (j : ℕ)
  deriving DecidableEq, Repr

open Edge

abbrev Cell := ℕ × ℕ
abbrev Frontier := List Edge

def rows (r : ℕ) := ((List.range r).map row).reverse
def cols (q : ℕ) := (List.range q).map col
def initial (r q : ℕ) := rows r ++ cols q
def finalPath (r q : ℕ) := cols q ++ rows r

def column (r j : ℕ) : List Cell := (List.range r).map (fun i => (i,j))
def cells (r q : ℕ) : List Cell := (List.range q).flatMap (column r)
def vertex (r : ℕ) (c : Cell) := r - c.1 + c.2

variable {r q i j k : ℕ} {a b d : Frontier} {c : Cell} {cs ds : List Cell}

theorem cells_succ (r q : ℕ) : cells r (q+1) = cells r q ++ column r q := by
  simp [cells, List.range_succ]

theorem mem_column : c ∈ column r j ↔ c.1 < r ∧ c.2 = j := by
  rcases c with ⟨i,k⟩
  simp [column, eq_comm]

theorem mem_cells : c ∈ cells r q ↔ c.1 < r ∧ c.2 < q := by
  simp [cells, mem_column, and_comm, and_left_comm]

theorem unique (r q : ℕ) : (cells r q).Nodup := by
  induction q with
  | zero => simp [cells]
  | succ q ih =>
    rw [cells_succ, List.nodup_append]
    refine ⟨ih, List.nodup_range.map (fun _ _ h => congrArg Prod.fst h), ?_⟩
    rintro a ha b hb rfl
    exact (Nat.ne_of_lt (mem_cells.mp ha).2) (mem_column.mp hb).2

theorem cell_count (r q : ℕ) : (cells r q).length = r*q := by
  induction q with
  | zero => simp [cells]
  | succ q ih => simp [cells_succ, ih, column, Nat.mul_succ]

/-- The two neighbors and every nonincident edge stay in place. The
prefix length counts edges before the row. Its far vertex has index
one more than that length. -/
def Adjacent (r : ℕ) (c : Cell) (a b : Frontier) : Prop :=
  ∃ p s : Frontier, p.length + 1 = vertex r c ∧
    a = p ++ row c.1 :: col c.2 :: s ∧ b = p ++ col c.2 :: row c.1 :: s

/-- A legal path of adjacent exchanges, in chronological order. -/
inductive Route (r : ℕ) : Frontier → List Cell → Frontier → Prop
  | nil (a) : Route r a [] a
  | cons {a b d c cs} (step : Adjacent r c a b) (tail : Route r b cs d) :
      Route r a (c :: cs) d

theorem Route.append (h : Route r a cs b) (g : Route r b ds d) :
    Route r a (cs ++ ds) d := by
  induction h with
  | nil => exact g
  | cons step _ ih => exact .cons step (ih g)

theorem Route.split (h : Route r a (cs ++ ds) b) :
    ∃ u, Route r a cs u ∧ Route r u ds b := by
  induction cs generalizing a with
  | nil => exact ⟨a, .nil _, h⟩
  | cons c cs ih =>
    cases h with
    | cons step tail =>
      obtain ⟨u, hl, hr⟩ := ih tail
      exact ⟨u, .cons step hl, hr⟩

/-- Completed columns, rows still to meet this column, the live column,
already crossed rows, and untouched columns. -/
def frontier (r q i j : ℕ) : Frontier :=
  cols j ++ ((List.range' i (r-i)).map row).reverse ++
    col j :: (rows i ++ (List.range' (j+1) (q-(j+1))).map col)

/-- A cut between two complete columns. -/
def seam (r q j : ℕ) : Frontier :=
  cols j ++ rows r ++ (List.range' j (q-j)).map col

theorem at_top (r : ℕ) (hj : j < q) : frontier r q 0 j = seam r q j := by
  unfold frontier seam
  rw [show q-j = q-(j+1)+1 by omega, List.range'_succ]
  simp [rows, List.range_eq_range']

theorem at_bottom (r q j : ℕ) : frontier r q r j = seam r q (j+1) := by
  simp [frontier, seam, cols, List.range_succ, List.append_assoc]

theorem step (q j : ℕ) (hi : i < r) :
    Adjacent r (i,j) (frontier r q i j) (frontier r q (i+1) j) := by
  refine ⟨cols j ++ ((List.range' (i+1) (r-(i+1))).map row).reverse,
    rows i ++ (List.range' (j+1) (q-(j+1))).map col, ?_, ?_, ?_⟩
  · simp [cols, vertex]; omega
  · unfold frontier
    rw [show r-i = r-(i+1)+1 by omega, List.range'_succ]
    simp [List.append_assoc]
  · simp [frontier, rows, List.range_succ, List.append_assoc]

theorem column_prefix (q j : ℕ) (hk : k ≤ r) :
    Route r (frontier r q 0 j) (column k j) (frontier r q k j) := by
  induction k with
  | zero => exact .nil _
  | succ k ih =>
    rw [show column (k+1) j = column k j ++ [(k,j)] by simp [column, List.range_succ]]
    exact (ih (by omega)).append (.cons (step _ _ hk) (.nil _))

theorem traverse_column (r : ℕ) (hj : j < q) :
    Route r (seam r q j) (column r j) (seam r q (j+1)) := by
  have h := column_prefix q j (le_refl r)
  rw [at_top r hj, at_bottom] at h
  exact h

theorem completed (r : ℕ) (hj : j ≤ q) :
    Route r (initial r q) (cells r j) (seam r q j) := by
  induction j with
  | zero =>
    have he : seam r q 0 = initial r q := by simp [seam, initial, cols, List.range_eq_range']
    rw [he]
    exact .nil _
  | succ j ih =>
    rw [cells_succ]
    exact (ih (by omega)).append (traverse_column r hj)

/-- The complete rectangle, including either empty axis. -/
theorem traverse (r q : ℕ) : Route r (initial r q) (cells r q) (finalPath r q) := by
  simpa [seam, finalPath] using completed r (le_refl q)

/-! ## Invariants at every cut -/

def rowName : Edge → Option ℕ | .row i => some i | .col _ => none
def colName : Edge → Option ℕ | .row _ => none | .col j => some j

def Shuffle (r q : ℕ) (p : Frontier) : Prop :=
  p.filterMap rowName = (List.range r).reverse ∧
  p.filterMap colName = List.range q ∧ p.length = r+q

theorem initial_shuffle (r q : ℕ) : Shuffle r q (initial r q) := by
  simp [Shuffle, initial, rows, cols, List.filterMap_map,
    rowName, colName]

theorem Adjacent.shuffle (h : Adjacent r c a b) (hs : Shuffle r q a) : Shuffle r q b := by
  obtain ⟨p,s,_,rfl,rfl⟩ := h
  simpa [Shuffle, rowName, colName] using hs

theorem Route.shuffle (h : Route r a cs b) (hs : Shuffle r q a) : Shuffle r q b := by
  induction h with
  | nil => exact hs
  | cons step _ ih => exact ih (step.shuffle hs)

/-- Both neighboring vertices exist. The only edge labels changed are
the two slots flanking the public middle vertex. -/
theorem Adjacent.positions (h : Adjacent r c a b) :
    0 < vertex r c ∧ vertex r c < a.length ∧
    a[vertex r c - 1]? = some (row c.1) ∧ a[vertex r c]? = some (col c.2) ∧
    b[vertex r c - 1]? = some (col c.2) ∧ b[vertex r c]? = some (row c.1) := by
  obtain ⟨p,s,hv,rfl,rfl⟩ := h
  rw [← hv]
  simp

theorem Adjacent.spectator (h : Adjacent r c a b) {k : ℕ}
    (hk : k + 1 ≠ vertex r c) (hk' : k ≠ vertex r c) : a[k]? = b[k]? := by
  obtain ⟨p,s,hv,rfl,rfl⟩ := h
  by_cases hl : k < p.length
  · rw [List.getElem?_append_left hl, List.getElem?_append_left hl]
  · rw [List.getElem?_append_right (le_of_not_gt hl),
      List.getElem?_append_right (le_of_not_gt hl),
      show k - p.length = k - p.length - 2 + 1 + 1 by omega]
    simp

/-- Public column-major order, with rows increasing inside a column. -/
def Before (c d : Cell) : Prop := c.2 < d.2 ∨ c.2 = d.2 ∧ c.1 < d.1

theorem ordered (r q : ℕ) : (cells r q).Pairwise Before := by
  induction q with
  | zero => simp [cells]
  | succ q ih =>
    rw [cells_succ, List.pairwise_append]
    refine ⟨ih, ?_, ?_⟩
    · rw [column, List.pairwise_map]
      exact List.pairwise_lt_range.imp (fun h => Or.inr ⟨rfl,h⟩)
    · intro u hu v hv
      exact Or.inl ((mem_column.mp hv).2.symm ▸ (mem_cells.mp hu).2)

theorem northwest {done todo : List Cell} {x y : Cell} (hs : cells r q = done ++ todo)
    (hx : x ∈ done) (hi : y.1 ≤ x.1) (hj : y.2 ≤ x.2) : y ∈ done := by
  have hx' := mem_cells.mp (show x ∈ cells r q by rw [hs]; exact List.mem_append_left _ hx)
  have hy : y ∈ cells r q := mem_cells.mpr ⟨hi.trans_lt hx'.1, hj.trans_lt hx'.2⟩
  have ho := ordered r q
  rw [hs] at hy ho
  rcases List.mem_append.mp hy with hd | ht
  · exact hd
  · have h := (List.pairwise_append.mp ho).2.2 x hx y ht
    unfold Before at h
    omega

/-- A reachable cut remembers only its public frontier and what remains
to be processed. Its chronological prefix is an existential witness. -/
def Ready (r q : ℕ) (p : Frontier) (todo : List Cell) : Prop :=
  ∃ done, cells r q = done ++ todo ∧ Route r (initial r q) done p

theorem ready_initial (r q : ℕ) : Ready r q (initial r q) (cells r q) := ⟨[],rfl,.nil _⟩

theorem Ready.shuffle (h : Ready r q a cs) : Shuffle r q a := by
  obtain ⟨_,_,hp⟩ := h
  exact hp.shuffle (initial_shuffle _ _)

theorem Ready.fresh (h : Ready r q a (c :: cs)) :
    c.1 < r ∧ c.2 < q ∧ c ∉ cs := by
  obtain ⟨p,e,_⟩ := h
  have hc : c ∈ cells r q := by rw [e]; exact List.mem_append_right _ List.mem_cons_self
  have hn := unique r q
  rw [e] at hn
  exact ⟨(mem_cells.mp hc).1, (mem_cells.mp hc).2, (List.nodup_cons.mp hn.of_append_right).1⟩

theorem Ready.advance (h : Ready r q a (c :: cs)) (ha : Adjacent r c a b) :
    Ready r q b cs := by
  obtain ⟨p,e,hp⟩ := h
  exact ⟨p ++ [c], by rw [e, List.append_assoc]; rfl, hp.append (.cons ha (.nil _))⟩

/-- Every public table slot occurs once even when no internal hit is present. -/
theorem once (hi : i < r) (hj : j < q) : (cells r q).count (i,j) = 1 :=
  List.count_eq_one_of_mem (unique r q) (mem_cells.mpr ⟨hi, hj⟩)

/-! ## Reversible matching-register split -/

abbrev BitTable (todo : List Cell) := {x : Cell // x ∈ todo} → Bool

def coordinates (r q : ℕ) : {x : Cell // x ∈ cells r q} ≃ Fin r × Fin q where
  toFun x := (⟨x.val.1, (mem_cells.mp x.property).1⟩, ⟨x.val.2, (mem_cells.mp x.property).2⟩)
  invFun x := ⟨(x.1.val,x.2.val), mem_cells.mpr ⟨x.1.isLt, x.2.isLt⟩⟩
  left_inv _ := rfl
  right_inv _ := rfl

def tableIndex (r q : ℕ) : BitTable (cells r q) ≃ (Fin r × Fin q → Bool) :=
  Equiv.arrowCongr (coordinates r q) (Equiv.refl _)

/-- This is a wire relabeling, not a measurement or an irreversible
erasure. The cell may mix the exposed bit with the middle vertex.
The reverse relabeling takes the recovered bit from the inverse cell. -/
def expose (h : c ∉ cs) : BitTable (c :: cs) ≃ Bool × BitTable cs where
  toFun T := (T ⟨c,List.mem_cons_self⟩, fun x => T ⟨x.val,List.mem_cons_of_mem c x.property⟩)
  invFun p x := if he : x.val = c then p.1 else
    p.2 ⟨x.val, (List.mem_cons.mp x.property).resolve_left he⟩
  left_inv T := by
    funext x
    by_cases he : x.val = c
    · obtain ⟨x,hx⟩ := x
      change x = c at he
      subst x
      simp
    · simp [he]
  right_inv p := by
    apply Prod.ext
    · simp
    · funext x
      have he : x.val ≠ c := by
        intro e
        exact h (e ▸ x.property)
      simp [he]

theorem Ready.expose_bit (h : Ready r q a (c :: cs)) (T : BitTable (c :: cs)) :
    (expose h.fresh.2.2 T).1 = T ⟨c, List.mem_cons_self⟩ ∧
    ∀ x : {p : Cell // p ∈ cs}, (expose h.fresh.2.2 T).2 x =
      T ⟨x.val, List.mem_cons_of_mem c x.property⟩ := ⟨rfl, fun _ => rfl⟩

theorem no_table_left (T U : BitTable []) : T = U := by
  funext x
  exact (List.not_mem_nil x.property).elim


/-- The number of pending occupied slots in one run. This count is
only used to prove the margin update, not to implement a rescan. -/
def pending (axis : Cell → ℕ) (k : ℕ) {cs : List Cell} (T : BitTable cs) : ℕ :=
  ∑ x ∈ cs.toFinset, if hx : x ∈ cs then
    if axis x = k ∧ T ⟨x,hx⟩ = true then 1 else 0
    else 0

theorem pending_step (axis : Cell → ℕ) (k : ℕ) (hc : c ∉ cs)
    (T : BitTable (c :: cs)) :
    pending axis k T =
      (if axis c = k ∧ (expose hc T).1 = true then 1 else 0) +
        pending axis k (expose hc T).2 := by
  unfold pending
  rw [List.toFinset_cons, Finset.sum_insert (by simpa using hc), dif_pos List.mem_cons_self]
  refine congrArg (Nat.add (if axis c = k ∧ (expose hc T).1 = true then 1 else 0)) ?_
  apply Finset.sum_congr rfl
  intro x hx
  have h := List.mem_toFinset.mp hx
  rw [dif_pos (List.mem_cons_of_mem c h), dif_pos h]
  rfl

/-- The old length in a run is its active capacity minus its unspent
hits. The two incident runs gain the very same bit, and every other
run has an unchanged old length. -/
theorem update_length (axis : Cell → ℕ) (k cap : ℕ) (hc : c ∉ cs)
    (T : BitTable (c :: cs)) (fits : pending axis k T ≤ cap) :
    cap - pending axis k (expose hc T).2 = cap - pending axis k T +
      (if axis c = k ∧ (expose hc T).1 = true then 1 else 0) := by
  rw [pending_step axis k hc T] at fits ⊢
  omega

theorem margins (hc : c ∉ cs) (T : BitTable (c :: cs)) (H K : ℕ)
    (hr : pending Prod.fst c.1 T ≤ H) (hq : pending Prod.snd c.2 T ≤ K) :
    let s := if (expose hc T).1 then 1 else 0
    H - pending Prod.fst c.1 (expose hc T).2 = H - pending Prod.fst c.1 T + s ∧
    K - pending Prod.snd c.2 (expose hc T).2 = K - pending Prod.snd c.2 T + s := by
  simpa using And.intro (update_length Prod.fst c.1 H hc T hr)
    (update_length Prod.snd c.2 K hc T hq)

theorem Adjacent.deterministic (h : Adjacent r c a b) (h' : Adjacent r c a d) : b = d := by
  obtain ⟨p,s,hp,rfl,rfl⟩ := h
  obtain ⟨u,v,hu,e,rfl⟩ := h'
  have he : p.length = u.length := by omega
  have eq : p = u := by
    calc
      p = (p ++ row c.1 :: col c.2 :: s).take p.length := by simp
      _ = (u ++ row c.1 :: col c.2 :: v).take u.length := by rw [e, he]
      _ = u := by simp
  subst u
  have : s = v := by simpa using e
  rw [this]

theorem Route.deterministic (h : Route r a cs b) (h' : Route r a cs d) : b = d := by
  induction h with
  | nil => cases h'; rfl
  | cons step tail ih =>
    cases h' with
    | cons step' tail' =>
      cases step.deterministic step'
      exact ih tail'

theorem Ready.remaining (h : Ready r q a cs) : Route r a cs (finalPath r q) := by
  obtain ⟨done,e,hp⟩ := h
  have ht := traverse r q
  rw [e] at ht
  obtain ⟨u,hu,htail⟩ := ht.split
  rw [hp.deterministic hu]
  exact htail

theorem Ready.next (h : Ready r q a (c :: cs)) :
    ∃! b, Adjacent r c a b ∧ Ready r q b cs := by
  cases h.remaining with
  | cons step tail =>
    exact ⟨_, ⟨step,h.advance step⟩, fun _ hx => hx.1.deterministic step⟩

/-! ## Exact travel of the moving vertex -/

/-- Number of edges traversed, starting at `p` and ending at the
southwest endpoint. Neither empty axes nor flat runs need a special
cost convention. -/
def travel (r : ℕ) (p : ℕ) : List Cell → ℕ
  | [] => p
  | c :: rest =>
    (p - vertex r c) + (vertex r c - p) + travel r (vertex r c) rest

theorem row_move (hi : i + 1 < r) (j : ℕ) :
    vertex r (i,j) = vertex r (i+1,j) + 1 := by unfold vertex; simp; omega

theorem column_move (hr : 0 < r) (j : ℕ) :
    vertex r (0,j+1) = vertex r (r-1,j) + r := by unfold vertex; simp; omega

private theorem partial_travel (hk : k ≤ r) (j : ℕ) (tail : List Cell) :
    travel r (r+j) (column k j ++ tail) =
      (k-1) + travel r (r-(k-1)+j) tail := by
  induction k generalizing tail with
  | zero => simp [column]
  | succ k ih =>
    rw [show column (k+1) j = column k j ++ [(k,j)] by simp [column, List.range_succ],
      List.append_assoc, ih (by omega)]
    simp only [List.singleton_append, travel, vertex, Nat.add_sub_cancel]
    omega

private theorem column_travel (hr : 0 < r) (j : ℕ) (tail : List Cell) :
    travel r j (column r j ++ tail) = (2*r-1) + travel r (j+1) tail := by
  have hstart : travel r j (column r j ++ tail) =
      r + travel r (r+j) (column r j ++ tail) := by
    have he : column r j = (0,j) :: (column r j).tail := by
      cases r with
      | zero => omega
      | succ k => simp [column, List.range_succ_eq_map]
    rw [he]
    simp only [List.cons_append, travel, vertex]
    omega
  rw [hstart, partial_travel (le_refl r), show r-(r-1)+j = j+1 by omega]
  omega

private theorem travel_append (hr : 0 < r) (q : ℕ) (tail : List Cell) :
    travel r 0 (cells r q ++ tail) = q * (2*r-1) + travel r q tail := by
  induction q generalizing tail with
  | zero => simp [cells]
  | succ q ih =>
    rw [cells_succ, List.append_assoc, ih, column_travel hr, Nat.succ_mul q]
    omega

theorem round_trip (r q : ℕ) : travel r 0 (cells r q) = 2*r*q := by
  by_cases hr : 0 < r
  · have h := travel_append hr q []
    rw [List.append_nil, travel, ← Nat.mul_succ, show (2*r-1).succ = 2*r by omega,
      Nat.mul_comm q] at h
    exact h
  · have : r = 0 := by omega
    have hnil : cells r q = [] := List.eq_nil_of_length_eq_zero (by rw [cell_count, this, zero_mul])
    rw [hnil, this]; simp [travel]


private def legs (r p q : ℕ) : List Cell → ℕ
  | [] => (p-q) + (q-p)
  | c :: tail => (p - vertex r c) + (vertex r c - p) + legs r (vertex r c) q tail

private theorem legs_snoc (r p q : ℕ) (cs : List Cell) (c : Cell) :
    legs r p q (cs ++ [c]) = legs r p (vertex r c) cs +
      (vertex r c - q) + (q - vertex r c) := by
  induction cs generalizing p with
  | nil => simp [legs, Nat.add_assoc]
  | cons x cs ih => rw [List.cons_append, legs, legs, ih]; omega

private theorem legs_reverse (r p q : ℕ) (cs : List Cell) :
    legs r p q cs.reverse = legs r q p cs := by
  induction cs generalizing p q with
  | nil => simp [legs, Nat.add_comm]
  | cons c cs ih => rw [List.reverse_cons, legs_snoc, ih, legs]; omega

private theorem travel_eq (r p : ℕ) (cs : List Cell) :
    travel r p cs = legs r p 0 cs := by
  induction cs generalizing p with
  | nil => simp [travel, legs]
  | cons c cs ih => rw [travel, legs, ih]

theorem reverse_round_trip (r q : ℕ) : travel r 0 (cells r q).reverse = 2*r*q := by
  rw [travel_eq, legs_reverse, ← travel_eq, round_trip]

/-! ## Coherent composition on changing logical bases -/

noncomputable section
open scoped Classical

/-- A typed version of a route, recording the changing source and target
spaces of the local kernels. Every step carries its own freshness proof. -/
inductive Path (r q : ℕ) : Frontier → List Cell → Frontier → Type
  | nil (a : Frontier) : Path r q a [] a
  | cons {a b d c cs} (avail : Ready r q a (c :: cs)) (next : Adjacent r c a b)
      (tail : Path r q b cs d) : Path r q a (c :: cs) d

theorem Route.path (h : Route r a cs b) (ha : Ready r q a cs) :
    Nonempty (Path r q a cs b) := by
  induction h with
  | nil => exact ⟨.nil _⟩
  | cons step _ ih =>
    obtain ⟨tail⟩ := ih (ha.advance step)
    exact ⟨.cons ha step tail⟩

instance : Subsingleton (Path r q a cs b) where
  allEq h g := by
    induction h with
    | nil => cases g; rfl
    | cons av step tail ih =>
      cases g with
      | cons av' step' tail' =>
        cases step.deterministic step'
        rw [ih tail']

def schedule (r q : ℕ) : Path r q (initial r q) (cells r q) (finalPath r q) :=
  Classical.choice ((traverse r q).path (ready_initial r q))

/-- A logical basis at each cut can contain its own shape and
matching promises. In particular its unspent bits may be indexed by
`BitTable todo`. A local matrix only has to be given on legal cuts. -/
abbrev Bases := Frontier → List Cell → Type

abbrev Layer (r q : ℕ) (L : Bases) :=
  ∀ {a b : Frontier} {c : Cell} {cs : List Cell},
    Ready r q a (c :: cs) → Adjacent r c a b →
      (L a (c :: cs) → ℂ) →ₗ[ℂ] (L b cs → ℂ)

variable {L : Bases}

def Path.product (K : Layer r q L) :
    {a : Frontier} → {cs : List Cell} → {b : Frontier} → Path r q a cs b →
      (L a cs → ℂ) →ₗ[ℂ] (L b [] → ℂ)
  | _, _, _, .nil _ => LinearMap.id
  | _, _, _, .cons av step tail => (tail.product K).comp (K av step)

variable {E : Type*} [AddCommGroup E] [Module ℂ E]

abbrev Encoding (L : Bases) (E : Type*) [AddCommGroup E] [Module ℂ E] :=
  ∀ (p : Frontier) (todo : List Cell), (L p todo → ℂ) →ₗ[ℂ] E

/-- A fixed chronological list of linear operations on one ambient
space. All coherently controlled branches use this same order. -/
def run (op : Cell → E →ₗ[ℂ] E) : List Cell → E →ₗ[ℂ] E
  | [] => LinearMap.id
  | c :: todo => (run op todo).comp (op c)

variable [∀ p t, Fintype (L p t)]

/-- One test per basis input of the entire local promised space,
including every allowed matching and all exterior controls. -/
def LocalAgreement (K : Layer r q L) (enc : Encoding L E) (op : Cell → E →ₗ[ℂ] E) : Prop :=
  ∀ {a b : Frontier} {c : Cell} {cs : List Cell}
    (av : Ready r q a (c :: cs)) (step : Adjacent r c a b) (x : L a (c :: cs)),
    op c (enc a (c :: cs) (Pi.single x 1)) = enc b cs (K av step (Pi.single x 1))

private theorem basis_ext {I : Type} [Fintype I] {f g : (I → ℂ) →ₗ[ℂ] E}
    (h : ∀ i : I, f (Pi.single i 1) = g (Pi.single i 1)) : f = g := by
  apply LinearMap.ext
  intro v
  have he : v = ∑ i, v i • (Pi.single i 1 : I → ℂ) := by
    funext i
    simp [Finset.sum_apply, Pi.single_apply]
  rw [he, map_sum, map_sum]
  exact Finset.sum_congr rfl fun i _ => by rw [map_smul, map_smul, h]

variable {K : Layer r q L} {enc : Encoding L E} {op : Cell → E →ₗ[ℂ] E}

theorem Path.intertwine (t : Path r q a cs b) (h : LocalAgreement K enc op) :
    (run op cs).comp (enc a cs) = (enc b []).comp (t.product K) := by
  induction t with
  | nil => rfl
  | @cons a m b c cs av step tail ih =>
    have hl : (op c).comp (enc a (c::cs)) = (enc m cs).comp (K av step) :=
      basis_ext (h av step)
    rw [run, Path.product, LinearMap.comp_assoc, hl,
      ← LinearMap.comp_assoc, ih, LinearMap.comp_assoc]

/-- Local basis verification implies a single intertwining identity on
all complex superpositions of the initial labels. No restriction to one
classical matching and no measurement of an interior bit is used. -/
theorem rectangle (h : LocalAgreement K enc op) :
    (run op (cells r q)).comp (enc (initial r q) (cells r q)) =
      (enc (finalPath r q) []).comp ((schedule r q).product K) :=
  (schedule r q).intertwine h

theorem run_append (op : Cell → E →ₗ[ℂ] E) (cs ds : List Cell) :
    run op (cs ++ ds) = (run op ds).comp (run op cs) := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    rw [List.cons_append, run, run, ih]
    rfl

theorem reverse_run {back : Cell → E →ₗ[ℂ] E} (cs : List Cell)
    (hinv : ∀ c ∈ cs, (back c).comp (op c) = LinearMap.id) :
    (run back cs.reverse).comp (run op cs) = LinearMap.id := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    have hi := ih (fun t ht => hinv t (List.mem_cons_of_mem _ ht))
    rw [List.reverse_cons, run_append]
    change ((back c).comp (run back cs.reverse)).comp ((run op cs).comp (op c)) = _
    rw [LinearMap.comp_assoc, ← LinearMap.comp_assoc (op c) (run op cs), hi]
    exact hinv c List.mem_cons_self

/-- Applying the reverse schedule to a logical output from the ideal
image reconstructs the input, including the unspent-bit register. -/
theorem rectangle_inverse (h : LocalAgreement K enc op) {back : Cell → E →ₗ[ℂ] E}
    (hinv : ∀ c ∈ cells r q, (back c).comp (op c) = LinearMap.id) :
    (run back (cells r q).reverse).comp
      ((enc (finalPath r q) []).comp ((schedule r q).product K)) =
        enc (initial r q) (cells r q) := by
  rw [← rectangle h, ← LinearMap.comp_assoc, reverse_run _ hinv]
  rfl

end

end Fourier.RectangleSchedule

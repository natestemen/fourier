import Fourier.StaircaseMeetingTags

/-!
# The two named edge fields and the next pending bit

The active operand is a fixed set of wires, even when a run has no
boxes left. In particular no interleaving of edges or sorting of the
unchanged part of the cut is needed at a crossing.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT RectangleSchedule RectangleSchedule.Geometry

variable {b k m n r q : ℕ} {a : FiniteExterior.Plan}

def join (f : Fin k ↪ Fin n) (g : Fin m ↪ Fin n) (sep : ∀ i j, f i ≠ g j) :
    Fin (k+m) ↪ Fin n where
  toFun := Fin.addCases f g
  inj' := by
    intro i j e
    cases i using Fin.addCases <;> cases j using Fin.addCases <;>
      simp only [Fin.addCases_left,Fin.addCases_right] at e
    · rw [f.injective e]
    · exact (sep _ _ e).elim
    · exact (sep _ _ e.symm).elim
    · rw [g.injective e]

theorem join_read (x : Bits n) (f : Fin k ↪ Fin n) (g : Fin m ↪ Fin n)
    (sep : ∀ i j, f i ≠ g j) : x ∘ join f g sep = Fin.append (x ∘ f) (x ∘ g) := by
  funext i
  cases i using Fin.addCases <;> simp [join]

namespace Shelf
variable (R : Shelf a b r q)

def lanes {e : Edge} (mem : e ∈ initial r q) : Fin (R.bits e) ↪ Fin R.width where
  toFun := R.slot mem
  inj' := by
    intro i j eq
    have t := Fin.natAdd_injective R.total (bitReserve b) eq
    have u := finSigmaFinEquiv.injective t
    exact Fin.cast_injective _ (eq_of_heq (Sigma.mk.inj_iff.mp u).2)

theorem separate {e f : Edge} (m : e ∈ initial r q) (l : f ∈ initial r q) (ne : e ≠ f)
    (i : Fin (R.bits e)) (j : Fin (R.bits f)) : R.lanes m i ≠ R.lanes l j := by
  intro h
  let z := R.pack (fun _ => false) (fun u _ => decide (e = u))
  have a : z (R.lanes m i) = true := (congrFun (R.at_slot _ _ m) i).trans (by simp)
  have c : z (R.lanes l j) = false := (congrFun (R.at_slot _ _ l) j).trans (by simp [ne])
  exact Bool.false_ne_true (c.symm.trans ((congrArg z h.symm).trans a))

theorem high {e : Edge} (m : e ∈ initial r q) (i : Fin (R.bits e)) :
    bitReserve b ≤ (R.lanes m i).val := Nat.le_add_right _ _

theorem named (i : Fin R.total) :
    ∃ e : Edge, ∃ mem : e ∈ initial r q, ∃ j : Fin (R.bits e),
      R.lanes mem j = Fin.natAdd (bitReserve b) i := by
  let L := initial r q
  let P := finSigmaFinEquiv (n := fun k => R.bits (L.get k))
  obtain ⟨⟨k,j⟩,rfl⟩ := P.surjective i
  let e := L.get k
  let u := L.idxOf e
  have he : e ∈ initial r q := List.get_mem _ _
  let k' : Fin L.length := ⟨u,List.idxOf_lt_length_iff.mpr he⟩
  have same : k' = k := Fin.ext (List.get_idxOf (initial_nodup _ _) _)
  have t : L.get k' = L.get k := congrArg L.get same
  refine ⟨e,he,j,?_⟩
  change Fin.natAdd (bitReserve b)
    (P ⟨k',Fin.cast (congrArg R.bits t.symm) j⟩) = Fin.natAdd (bitReserve b) (P ⟨k,j⟩)
  have eq (l : Fin L.length) (v : l = k) :
      P ⟨l,Fin.cast (congrArg R.bits (congrArg L.get v).symm) j⟩ = P ⟨k,j⟩ := by
    subst l
    rfl
  exact congrArg (Fin.natAdd (bitReserve b)) (eq _ same)

end Shelf

structure Window (r q : ℕ) where
  cell : Cell
  pending : Fin (bitReserve b)
  row : Edge.row cell.1 ∈ initial r q
  col : Edge.col cell.2 ∈ initial r q

namespace Window
variable (w : Window (b := b) r q) (R : Shelf a b r q)

def pin : Fin 1 ↪ Fin R.width :=
  ⟨fun _ => w.pending.castAdd R.total,fun _ _ _ => Subsingleton.elim _ _⟩

def edges := join (R.lanes w.row) (R.lanes w.col) (R.separate w.row w.col (by simp))

abbrev width := 1 + (R.bits (.row w.cell.1) + R.bits (.col w.cell.2))

def focus : Fin (w.width R) ↪ Fin R.width :=
  join (w.pin R) (w.edges R) (by
    intro i j e
    have h : (w.pin R i).val < bitReserve b := w.pending.isLt
    rw [e] at h
    cases j using Fin.addCases <;> simp only [edges,join,Function.Embedding.coeFn_mk,
      Fin.addCases_left,Fin.addCases_right] at h
    · exact (R.high w.row _).not_gt h
    · exact (R.high w.col _).not_gt h)

theorem size : w.width R ≤ 1 + 20*a.K*a.D := by
  have bound (e : Edge) : R.bits e ≤ 10*a.K*a.D := by
    apply (MeetingEdge.size a _).trans
    exact Nat.mul_le_mul (by have := a.positive;omega) (by have := a.depth;omega)
  exact Nat.add_le_add_left ((Nat.add_le_add (bound _) (bound _)).trans_eq (by ring)) _

theorem read (v : Bits (bitReserve b)) (F : ∀ e, Bits (R.bits e)) :
    R.pack v F ∘ w.focus R = Fin.append (fun _ : Fin 1 => v w.pending)
      (Fin.append (F (.row w.cell.1)) (F (.col w.cell.2))) := by
  erw [focus,join_read,edges,join_read]
  have hit : R.pack v F ∘ w.pin R = fun _ => v w.pending := by
    funext i
    exact Fin.append_left _ _ _
  rw [hit]
  exact congrArg (Fin.append _) (congrArg₂ Fin.append (R.at_slot v F w.row) (R.at_slot v F w.col))

theorem away {x y : Bits (bitReserve b)} {F G : ∀ e, Bits (R.bits e)}
    (p : ∀ i, i ≠ w.pending → x i = y i)
    (c : ∀ e ∈ initial r q, ¬incident w.cell e → F e = G e) :
    SameOutside (w.focus R) (R.pack x F) (R.pack y G) := by
  intro j miss
  change Fin (bitReserve b+R.total) at j
  cases j using Fin.addCases with
  | left i =>
    by_cases t : i = w.pending
    · subst i
      exact (miss ⟨(0 : Fin 1).castAdd _,by simp [focus,join,pin,width]⟩).elim
    simp only [Shelf.pack,Fin.append_left,p i t]
  | right i =>
    obtain ⟨e,h,l,v⟩ := R.named i
    rw [← v] at miss ⊢
    have quiet : ¬incident w.cell e := by
      rintro (rfl|rfl)
      · exact miss ⟨Fin.natAdd 1 (l.castAdd _),by simp [focus,join,edges,width]⟩
      · exact miss ⟨Fin.natAdd 1 (Fin.natAdd _ l),by simp [focus,join,edges,width]⟩
    exact (congrFun (R.at_slot x F h) l).trans
      ((congrFun (c e h quiet) l).trans (congrFun (R.at_slot y G h) l).symm)

end Window

def window (S : Site b) (space : S.todo.length < bitReserve b) : Window (b := b) S.rows S.cols :=
  let hit := S.ready.fresh
  ⟨S.cell,⟨_,space⟩,
   by simp [initial,RectangleSchedule.rows,RectangleSchedule.cols,hit.1],
   by simp [initial,RectangleSchedule.rows,RectangleSchedule.cols,hit.2.1]⟩

end Fourier.Staircase.Sweep.Mobile.MeetingEdge

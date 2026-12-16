import Fourier.OpenLaneIncidence

/-!
# The unmatched and incident endpoints partition every input word

Both lists contain the individual entries of independent input
permutations, exactly once each. Their address maps depend on the
run sizes and the matching bits, independently of the permutation
values.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Inbound.MatchCircuit
open Young UnitGrid Young.Cut.Panel Contents Edge EndSpace Strip DiagramWindow
variable {g : Geometry} {r q i j m k : ℕ} (s : g.Opposite r q) (x : g.OpenInput r q)

theorem address_bijective (S : Series (m+k) q) (e : S.cut 0 = m) :
    Function.Bijective (address S e) := by
  have unique (a b : (i : Fin q) × Fin (S.amount i.val))
      (eq : (S.interval a.1).slot a.2 = (S.interval b.1).slot b.2) : a = b := by
    obtain ⟨i,t⟩ := a
    obtain ⟨j,u⟩ := b
    change (S.interval i).slot t = (S.interval j).slot u at eq
    rcases lt_trichotomy i j with h|h|h
    · exact ((S.apart h t u).ne eq).elim
    · subst j
      exact congrArg (Sigma.mk i) ((S.interval i).inj eq)
    · exact ((S.apart h u t).ne eq.symm).elim
  constructor
  · intro i j h
    apply (Young.Cut.tailBand m k).inj
    rw [← address_eq S e i,← address_eq S e j,h]
  · rintro ⟨i,t⟩
    let v := (S.interval i).slot t
    have low : m ≤ v.val := e.symm.le.trans ((S.mono (Nat.zero_le _) i.isLt.le).trans (S.bounds i t).1)
    let u : Fin k := ⟨v.val-m,by omega⟩
    refine ⟨u,unique _ _ ?_⟩
    rw [address_eq]
    exact Fin.ext (Nat.add_sub_of_le low)

def anyLive : Live s x := ((allLanes s x).symm (fun _ => 1,fun _ => 1)).1

theorem row_low (i : Fin r) (j : ℕ) : (rowRuns x).amount i.val ≤ rowLabel x i.val j :=
  Nat.le_add_right _ _

theorem col_low (j : Fin q) (i : ℕ) : old x j.val ≤ colLabel x i j.val :=
  Nat.le_add_right _ _

theorem row_mono_label (i : ℕ) : Monotone (rowLabel x i) :=
  monotone_nat_of_le_succ fun j => by rw [row_next];exact Nat.le_add_right _ _

theorem col_mono_label (j : ℕ) : Monotone (fun i => colLabel x i j) :=
  monotone_nat_of_le_succ fun i => by rw [col_next];exact Nat.le_add_right _ _

include s in
theorem row_entry (i : Fin r) (a : Fin ((rowRuns x).amount i.val)) :
    a.val < g.capacity (row i.val) :=
  a.isLt.trans_le ((row_low x i q).trans_eq (full_row s x (anyLive s x) i.isLt))

include s in
theorem col_entry (j : Fin q) (a : Fin (old x j.val)) :
    a.val < g.capacity (col j.val) :=
  a.isLt.trans_le ((col_low x j r).trans_eq (full_column s x (anyLive s x) j.isLt))

include s in
theorem row_hit_address (i : Fin r) {a : ℕ} (lo : (rowRuns x).amount i.val ≤ a)
    (hi : a < g.capacity (row i.val)) :
    ∃ j : Fin q, booked x.bits (i.val,j.val) = 1 ∧ rowLabel x i.val j.val = a := by
  rw [← full_row s x (anyLive s x) i.isLt] at hi
  suffices ∀ p ≤ q, a < rowLabel x i.val p →
      ∃ j : Fin q, booked x.bits (i.val,j.val) = 1 ∧ rowLabel x i.val j.val = a from this q le_rfl hi
  intro p
  induction p with
  | zero => simp [rowLabel,lo.not_gt]
  | succ p ih =>
    intro h up
    by_cases before : a < rowLabel x i.val p
    · exact ih (by omega) before
    rw [row_next] at up
    have t := booking x i.val p
    exact ⟨⟨p,h⟩,by dsimp;omega,by dsimp;omega⟩

abbrev RowSlots (g : Geometry) (r : ℕ) := (i : Fin r) × Fin (g.capacity (row i.val))
abbrev ColSlots (g : Geometry) (q : ℕ) := (j : Fin q) × Fin (g.capacity (col j.val))

def rowAddress : Fin (rowCount x) ⊕ Hit x → RowSlots g r
  | .inl u =>
      let a := address (rowRuns x) rfl u
      ⟨a.1,⟨a.2.val,row_entry s x a.1 a.2⟩⟩
  | .inr c => ⟨c.val.1,⟨_,row_inside s x (anyLive s x) c⟩⟩

def colAddress : Fin (left x 0) ⊕ Hit x → ColSlots g q
  | .inl u =>
      let a := address (runs x) rfl u
      ⟨a.1,⟨a.2.val,col_entry s x a.1 a.2⟩⟩
  | .inr c => ⟨c.val.2,⟨_,col_inside s x (anyLive s x) c⟩⟩

theorem rows_onto : Function.Surjective (rowAddress s x) := by
  rintro ⟨i,t⟩
  by_cases old : t.val < (rowRuns x).amount i.val
  · obtain ⟨u,hu⟩ := (address_bijective (rowRuns x) rfl).2 ⟨i,⟨_,old⟩⟩
    refine ⟨.inl u,?_⟩
    exact congrArg (fun a => (⟨a.1,⟨_,row_entry s x a.1 a.2⟩⟩ : RowSlots g r)) hu
  · obtain ⟨j,h,e⟩ := row_hit_address s x i (le_of_not_gt old) t.isLt
    exact ⟨.inr ⟨(i,j),h⟩,congrArg (Sigma.mk i) (Fin.ext e)⟩

theorem cols_onto : Function.Surjective (colAddress s x) := by
  rintro ⟨j,t⟩
  by_cases low : t.val < old x j.val
  · obtain ⟨u,hu⟩ := (address_bijective (runs x) rfl).2 ⟨j,⟨_,low⟩⟩
    refine ⟨.inl u,?_⟩
    exact congrArg (fun a => (⟨a.1,⟨_,col_entry s x a.1 a.2⟩⟩ : ColSlots g q)) hu
  · obtain ⟨i,hi,h,e⟩ := hit_address s x (anyLive s x) j.isLt (le_of_not_gt low) t.isLt
    exact ⟨.inr ⟨(⟨i,hi⟩,j),h⟩,congrArg (Sigma.mk j) (Fin.ext e)⟩


private theorem split_injective {U H I : Type} {k n : I → ℕ}
    (X : U → (i : I) × Fin (k i)) (inj : Function.Injective X)
    (fit : ∀ i (t : Fin (k i)), t.val < n i)
    (Y : H → (i : I) × Fin (n i)) (hy : Function.Injective Y)
    (low : ∀ t, k (Y t).1 ≤ (Y t).2.val) :
    Function.Injective (Sum.elim
      (fun u => (⟨(X u).1,⟨_,fit _ (X u).2⟩⟩ : (i : I) × Fin (n i))) Y) := by
  let lift : ((i : I) × Fin (k i)) → ((i : I) × Fin (n i)) :=
    fun a => ⟨a.1,⟨_,fit _ a.2⟩⟩
  have linj : Function.Injective lift := by
    rintro ⟨i,x⟩ ⟨j,y⟩ he
    have e : i = j := congrArg Sigma.fst he
    subst j
    have z : x.val = y.val := congrArg (fun a => a.2.val) he
    exact congrArg (Sigma.mk i) (Fin.ext z)
  have sep (u : U) (t : H) : lift (X u) ≠ Y t := by
    intro he
    have h : k (lift (X u)).1 ≤ (lift (X u)).2.val := he.symm ▸ low t
    exact (X u).2.isLt.not_ge h
  rintro (a|a) (b|b) he
  · exact congrArg Sum.inl (inj (linj he))
  · exact (sep a b he).elim
  · exact (sep b a he.symm).elim
  · exact congrArg Sum.inr (hy he)

theorem rows_injective : Function.Injective (rowAddress s x) := by
  let Y := fun c : Hit x => (⟨c.val.1,⟨_,row_inside s x (anyLive s x) c⟩⟩ : RowSlots g r)
  have inj : Function.Injective Y := by
    intro c d e
    let a : A s x := (anyLive s x,identity x)
    let p := allLanes s x a
    have cert : Explains s x a p := (realizes s x a).1
    have eq : rowEnd x p c = rowEnd x p d := congrArg
      (fun t : RowSlots g r => rowRank g t.1.val + image (p.1 t.1)⁻¹ t.2.val) e
    have same := (cert.pin s x c).edge.trans (eq.trans (cert.pin s x d).edge.symm)
    exact (cert.pin s x c).edge_unique s x (cert.pin s x d) (image_injective _ same)
  intro a b he
  apply split_injective (address (rowRuns x) rfl) (address_bijective _ _).1 (row_entry s x)
    Y inj (fun c => row_low x c.val.1 c.val.2.val)
  cases a <;> cases b <;> exact he

theorem cols_injective : Function.Injective (colAddress s x) := by
  let Y := fun c : Hit x => (⟨c.val.2,⟨_,col_inside s x (anyLive s x) c⟩⟩ : ColSlots g q)
  have inj : Function.Injective Y := by
    intro c d e
    let a : A s x := (anyLive s x,identity x)
    let p := allLanes s x a
    have cert : Explains s x a p := (realizes s x a).1
    have eq : colEnd x p c = colEnd x p d := congrArg
      (fun t : ColSlots g q => g.rank t.1.val + image (p.2 t.1)⁻¹ t.2.val) e
    exact (cert.pin s x c).edge_unique s x (cert.pin s x d) eq
  intro a b he
  apply split_injective (address (runs x) rfl) (address_bijective _ _).1 (col_entry s x)
    Y inj (fun c => col_low x c.val.2 c.val.1.val)
  cases a <;> cases b <;> exact he

def rowLayout : Fin (rowCount x) ⊕ Hit x ≃ RowSlots g r :=
  Equiv.ofBijective (rowAddress s x) ⟨rows_injective s x,rows_onto s x⟩

def colLayout : Fin (left x 0) ⊕ Hit x ≃ ColSlots g q :=
  Equiv.ofBijective (colAddress s x) ⟨cols_injective s x,cols_onto s x⟩

end Fourier.RectangleSchedule.Geometry.Inbound.MatchCircuit

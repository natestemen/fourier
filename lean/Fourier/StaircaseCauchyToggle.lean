import Fourier.StaircaseCauchyCatalog

/-!
# Applying an entire loaded mask by XOR

The temporary output bank may be shared by a batch of requests.
The loader is reversed only after the complete mask has been applied.
The mask can depend on every bit it changes, provided that its value
is invariant under the complete change.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT CliffordT.Boolean CliffordT.Reversible Fmm.Rect

section Lines
variable {q : ℕ} {I : Type}
    (toBit : I ↪ Fin q) (ctrl : I → Fin q)
    (sep : ∀ i j, ctrl i ≠ toBit j)

def toggles (l : List I) : List (Reversible q) :=
  l.map (fun i => .cx (ctrl i) (toBit i) (sep i i))

theorem toggles_cost (l : List I) :
    (lower (toggles toBit ctrl sep l)).length = l.length := by
  simp [lower_length,toggles,List.map_map,Function.comp_def,price]

theorem untouched (l : List I) (x : Bits q) (j : Fin q) (e : ∀ i ∈ l, j ≠ toBit i) :
    execute (toggles toBit ctrl sep l) x j = x j := by
  induction l generalizing x with
  | nil => rfl
  | cons i l ih =>
    simp only [List.forall_mem_cons] at e
    rw [toggles,List.map_cons,execute_cons,← toggles,ih _ e.2,cx_other _ e.1]

theorem touched (l : List I) (h : l.Nodup) (x : Bits q) (j : I) (e : j ∈ l) :
    execute (toggles toBit ctrl sep l) x (toBit j) = (x (toBit j) ^^ x (ctrl j)) := by
  induction l generalizing x with
  | nil => contradiction
  | cons i l ih =>
    obtain ⟨fresh,nd⟩ := List.nodup_cons.mp h
    rw [toggles,List.map_cons,execute_cons,← toggles]
    rcases List.mem_cons.mp e with rfl|e
    · rw [untouched _ _ _ _ _ _ (fun t ht => toBit.injective.ne
        (fun eq : j = t => fresh (eq.symm ▸ ht))),cx_target]
    · rw [ih nd _ e,cx_other _ (toBit.injective.ne (fun hit : j = i => fresh (hit ▸ e))),
        cx_other _ (sep _ _)]

end Lines

variable {m n k b c : ℕ} {T : Type}
    (E : LaneMap T n m k)

theorem spectator (t : T) (z z' : Fin k → Bits n) (p : Fin m) (off : ∀ i, p ≠ E.slot i) :
    E.encode (t,z) p = E.encode (t,z') p := by
  suffices ∀ s : Finset (Fin k × Fin n), ∀ y : Fin k → Bits n,
      (∀ i j, (i,j) ∉ s → y i j = z' i j) → E.encode (t,y) p = E.encode (t,z') p from
    this Finset.univ z (by simp)
  intro s
  induction s using Finset.induction_on with
  | empty =>
    intro y h
    rw [show y = z' from funext fun i => funext fun j => h i j (by simp)]
  | @insert w s free ih =>
    obtain ⟨i,j⟩ := w
    intro y h
    by_cases e : y i j = z' i j
    · apply ih y
      intro u v hv
      by_cases a : (u,v) = (i,j)
      · obtain ⟨rfl,rfl⟩ := Prod.mk.inj a
        exact e
      exact h u v (by simp [hv,a])
    · let y' := Function.update y i (CliffordT.flip j (y i))
      have eq : E.encode (t,y') p = E.encode (t,y) p := by
        unfold y'; rw [E.flipAt,flip_other (off _)]
      rw [← eq]
      apply ih y'
      intro u v hv
      by_cases a : u = i
      · subst u
        by_cases d : v = j
        · subst v
          simp only [y',Function.update_self,flip_self]
          cases hy : y i j <;> cases hz : z' i j <;> simp_all
        · simp only [y',Function.update_self,flip_other d]
          exact h i v (by simp [hv,d])
      · rw [show y' u = y u from Function.update_of_ne a _ _]
        exact h u v (by simp [a,hv])

variable (u : Fin b ↪ Fin n)

def mask (x : Bits n) (y : Bits b) := fill u x (fun i => x (u i) ^^ y i)

def lines : Fin k × Fin b ↪ Fin m where
  toFun i := E.slot (i.1,u i.2)
  inj' i j e := by
    have t := Prod.mk.inj (E.slot.injective e)
    exact Prod.ext t.1 (u.injective t.2)

def heads (c : ℕ) := (lines E u).trans (front m c (k*b))

def tails (m c : ℕ) (i : Fin k × Fin b) := Loader.port m c k b i.1 i.2

theorem separate (i j : Fin k × Fin b) : tails m c i ≠ heads E u c j :=
  Loader.disjoint (E.wire (u j.2)) i.1 j.1 i.2

def xs (c : ℕ) :=
  toggles (heads E u c) (tails m c) (separate E u) (Finset.univ : Finset (Fin k × Fin b)).toList

theorem xs_cost : (lower (xs E u c)).length = k*b := by
  rw [xs,toggles_cost]
  simp

theorem xs_apply (t : T) (z : Fin k → Bits n) (f : Fin k → Bits b) :
    execute (xs E u c) (Boolean.Bank.state c (E.encode (t,z)) f) =
      Boolean.Bank.state c (E.encode (t,fun i => mask u (z i) (f i))) f := by
  have old (x : Bits m) (j : Fin m) :
      Boolean.Bank.state c x f (front m c (k*b) j) = x j := layout_input _ _ _
  funext j
  by_cases e : ∃ i, heads E u c i = j
  · obtain ⟨i,rfl⟩ := e
    rw [xs,touched _ _ _ _ (Finset.nodup_toList _) _ _ (by simp)]
    have bit : Boolean.Bank.state c (E.encode (t,z)) f (tails m c i) = f i.1 i.2 :=
      Boolean.Bank.state_right _ _ _ _
    rw [bit,heads,Function.Embedding.trans_apply,old,old]
    change (E.encode (t,z) (E.slot (i.1,u i.2)) ^^ f i.1 i.2) =
      E.encode (t,fun j => mask u (z j) (f j)) (E.slot (i.1,u i.2))
    rw [E.read,E.read,mask,fill_apply]
  · rw [xs,untouched _ _ _ _ _ _ (fun i _ h => e ⟨i,h.symm⟩)]
    by_cases low : j.val < m
    · let p := (⟨j,low⟩ : Fin m)
      rw [show j = front m c (k*b) p from Fin.ext rfl,old,old]
      by_cases hit : ∃ i, E.slot i = p
      · obtain ⟨⟨i,v⟩,hv⟩ := hit
        rw [← hv,E.read,E.read,mask,fill_outside]
        rintro ⟨d,rfl⟩
        exact e ⟨(i,d),congrArg (front m c (k*b)) hv⟩
      · exact spectator E t _ _ p (fun i h => hit ⟨i,h.symm⟩)
    · simp [Boolean.Bank.state,layout,low]

end Fourier.Staircase.Cauchy

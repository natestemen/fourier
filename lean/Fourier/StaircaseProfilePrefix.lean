import Fourier.StaircaseProfileColumn

/-!
# Extra scratch before the active crossing register

Prepending blank wires leaves both the ordinary edge code and the
logical cut untouched. This placement emits no wire permutations.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Prefix
open CliffordT Sweep

variable {q Q k : ℕ} (fit : k+q = Q)

def pins : Fin q ↪ Fin Q :=
  Function.Embedding.trans ⟨Fin.natAdd k,Fin.natAdd_injective _ _⟩ (finCongr fit).toEmbedding

def code : Bits q ↪ Bits Q where
  toFun x := Fin.append (blank k) x ∘ Fin.cast fit.symm
  inj' := by
    subst Q
    intro x y e
    funext i
    change Fin.append (blank k) x = Fin.append (blank k) y at e
    simpa only [Fin.append_right] using congrFun e (i.natAdd k)

def keep := Code.encode (code fit)
def lift (g : Circuit q) := place (pins fit) g

theorem length (g : Circuit q) : (lift fit g).length = g.length := place_length _ _

theorem run (g : Circuit q) (v : State q) :
    eval (lift fit g) (keep fit v) = keep fit (eval g v) := by
  subst Q
  rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr v]
  simp only [map_sum,map_smul]
  refine Finset.sum_congr rfl fun x _ => congrArg (_ • ·) ?_
  rw [keep,Code.basis]
  ext y
  by_cases ok : y ∈ Set.range (code (rfl : k+q = _))
  · obtain ⟨a,rfl⟩ := ok
    have same : SameOutside (pins (rfl : k+q = _)) (code rfl x) (code rfl a) := by
      intro i off
      cases i using Fin.addCases with
      | right j => exact (off ⟨j,rfl⟩).elim
      | left j =>
        change Fin.append (blank k) x (j.castAdd q) = Fin.append (blank k) a (j.castAdd q)
        rw [Fin.append_left,Fin.append_left]
    have read (z : Bits q) :
        code (rfl : k+q = _) z ∘ pins (rfl : k+q = _) = z :=
      funext fun i => Fin.append_right (blank k) z i
    rw [lift,eval_place,slice_basis _ same,read,read,Code.present]
  · obtain ⟨i,ne⟩ : ∃ i : Fin k, false ≠ y (i.castAdd q) := by
      by_contra! h
      apply ok
      refine ⟨y ∘ pins (rfl : k+q = _),?_⟩
      funext i
      change Fin.append (blank k) _ i = _
      cases i using Fin.addCases with
      | left j => rw [Fin.append_left]; exact h j
      | right j => rw [Fin.append_right];rfl
    have off : ¬ ∃ j, pins (rfl : k+q = _) j = i.castAdd q := by
      rintro ⟨j,h⟩
      change j.natAdd k = i.castAdd q at h
      have := congrArg Fin.val h
      simp only [Fin.val_natAdd,Fin.val_castAdd] at this
      omega
    have bad : code (rfl : k+q = _) x (i.castAdd q) ≠ y (i.castAdd q) := by
      change Fin.append (blank k) x (i.castAdd q) ≠ _
      rw [Fin.append_left]
      exact ne
    rw [lift,column_outside _ _ _ _ _ off bad,Code.outside _ _ _ ok]

variable (b m extra : ℕ)
theorem size : extra + Site.fullSize b m = Site.fullSize b (extra+m) :=
  (Nat.add_assoc ..).symm

theorem pad (x : Bits (storeSize b)) :
    code (size b m extra) (Sweep.pad b m x) = Sweep.pad b (extra+m) x := by
  have h : blank (extra+m) = Fin.append (blank extra) (blank m) := by
    funext i
    cases i using Fin.addCases <;> simp only [Fin.append_left,Fin.append_right] <;> rfl
  change Fin.append (blank extra) (Fin.append (blank m) _) ∘ _ = Fin.append (blank (extra+m)) _
  rw [h,Fin.append_assoc]
  rfl

theorem encoded {g : RectangleSchedule.Geometry} {a : RectangleSchedule.Frontier}
    {cs : List RectangleSchedule.Cell} (x : g.Cut a cs → ℂ) :
    keep (size b m extra) (recorded b m x) = recorded b (extra+m) x := by
  simp only [keep,recorded,map_sum,map_smul,Code.basis,pad]

end Fourier.Staircase.Profile.Prefix

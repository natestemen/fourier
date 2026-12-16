import Fourier.CliffordT

/-!
# Placement of an elementary word on arbitrary physical wires

In every slice obtained by fixing spectator bits, the embedded word
has exactly its original action. The amplitudes within and between
slices are arbitrary. Thus a local exact identity can be reused inside
a larger circuit without any assumption of separable input states.
-/

namespace Fourier.CliffordT

variable {n m : ℕ} (f : Fin n ↪ Fin m)

/-- Reindex every instruction, retaining the chronological order. -/
def place (gs : Circuit n) : Circuit m := gs.map (Gate.place f)

@[simp] theorem place_length (gs : Circuit n) : (place f gs).length = gs.length := by
  simp [place]

@[simp] theorem place_append (gs hs : Circuit n) :
    place f (gs ++ hs) = place f gs ++ place f hs := by simp [place]

theorem place_reverse (gs : Circuit n) : place f (reverse gs) = reverse (place f gs) := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    rw [reverse_cons,place_append,ih]
    change _ = reverse (g.place f :: place f gs)
    rw [reverse_cons,Gate.dagger_place]
    rfl

noncomputable section

/-- Insert the local bits in the selected wires, retaining all other bits. -/
def fill (b : Bits m) (a : Bits n) : Bits m := Function.extend f a b

@[simp] theorem fill_apply (b : Bits m) (a : Bits n) (i : Fin n) :
    fill f b a (f i) = a i := f.injective.extend_apply a b i

theorem fill_outside (b : Bits m) (a : Bits n) (j : Fin m) (hj : ¬∃ i, f i = j) :
    fill f b a j = b j := Function.extend_apply' _ _ _ hj

@[simp] theorem fill_self (b : Bits m) : fill f b (b ∘ f) = b := by
  funext j
  by_cases hj : ∃ i, f i = j
  · obtain ⟨i,rfl⟩ := hj
    exact fill_apply _ _ _ i
  · exact fill_outside f b _ _ hj

theorem fill_flip (b : Bits m) (a : Bits n) (i : Fin n) :
    flip (f i) (fill f b a) = fill f b (flip i a) := by
  funext j
  by_cases hj : ∃ l, f l = j
  · obtain ⟨l,rfl⟩ := hj
    simp [flip]
  · rw [flip_other (fun eq => hj ⟨i,eq.symm⟩),fill_outside _ _ _ _ hj,
      fill_outside _ _ _ _ hj]

theorem Gate.jump_place (g : Gate n) (b : Bits m) (a : Bits n) :
    (g.place f).jump (fill f b a) = fill f b (g.jump a) := by
  cases g with
  | cx c i ne =>
    cases h : a c <;> simp [place,jump,controlledFlip,h,fill_flip]
  | _ => simp [place,jump,fill_flip]

theorem Gate.diag_place (g : Gate n) (b : Bits m) (a : Bits n) :
    (g.place f).diag (fill f b a) = g.diag a := by
  cases g <;> simp [place,diag]

theorem Gate.off_place (g : Gate n) : (g.place f).off = g.off := by cases g <;> rfl

/-- Fix all spectator bits. No normalization or factorization is required. -/
def slice (b : Bits m) (x : State m) : State n := WithLp.toLp 2 fun a => x (fill f b a)

theorem Gate.slice_unitary (g : Gate n) (b : Bits m) (x : State m) :
    slice f b ((g.place f).unitary x) = g.unitary (slice f b x) := by
  ext a
  change (g.place f).raw x (fill f b a) = g.raw (slice f b x) a
  rw [raw,diag_place,off_place,jump_place]
  rfl

theorem slice_eval (gs : Circuit n) (b : Bits m) (x : State m) :
    slice f b (eval (place f gs) x) = eval gs (slice f b x) := by
  induction gs generalizing x with
  | nil => rfl
  | cons g gs ih =>
    change slice f b (eval (place f gs) ((g.place f).unitary x)) = _
    rw [ih,Gate.slice_unitary]
    rfl

theorem eval_place (gs : Circuit n) (b : Bits m) (x : State m) :
    eval (place f gs) x b = eval gs (slice f b x) (b ∘ f) := by
  rw [← slice_eval]
  change _ = eval (place f gs) x (fill f b (b ∘ f))
  rw [fill_self]

theorem place_congr {gs hs : Circuit n} (he : eval gs = eval hs) :
    eval (place f gs) = eval (place f hs) := by
  ext x b
  rw [eval_place,eval_place,he]

theorem column_outside (gs : Circuit n) (a b : Bits m) (j : Fin m)
    (hj : ¬∃ i, f i = j) (diff : a j ≠ b j) :
    eval (place f gs) (EuclideanSpace.basisFun (Bits m) ℂ a) b = 0 := by
  have hzero : slice f b (EuclideanSpace.basisFun (Bits m) ℂ a) = 0 := by
    ext w
    change EuclideanSpace.basisFun (Bits m) ℂ a (fill f b w) = 0
    rw [EuclideanSpace.basisFun_apply,PiLp.single_apply,if_neg]
    intro eq
    exact diff ((congrFun eq j).symm.trans (fill_outside _ _ _ _ hj))
  rw [eval_place,hzero,map_zero]
  rfl

end
end Fourier.CliffordT

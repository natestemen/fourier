import Fourier.FmmSquareWalk

/-!
# Running a whole word under untouched tags

Two final bits mark the live sector and two disjoint rejection
sectors. The star circuit is placed on all the other wires without
adding controls to any gates. On a rejection sector the entire word
is absorbed into a change of encoding of that private space.
-/

noncomputable section
namespace Fourier.CliffordT.FlagPair
open Fmm

variable {n : ℕ}

def split : Bits (n+1) ≃ Bool × Bits n where
  toFun w := (w (Fin.last n), fun i => w i.castSucc)
  invFun t := Fin.snoc (α := fun _ => Bool) t.2 t.1
  left_inv w := Fin.snoc_init_self (α := fun _ => Bool) w
  right_inv _ := Prod.ext (Fin.snoc_last (α := fun _ => Bool) _ _)
    (funext (Fin.snoc_castSucc (α := fun _ => Bool) _ _))

def join (x y : State n) : State (n+1) :=
  WithLp.toLp 2 fun w => if (split w).1 then y (split w).2 else x (split w).2

theorem join_at (x y : State n) (b : Bool) (w : Bits n) :
    join x y (split.symm (b,w)) = if b then y w else x w := by
  change (if (split (split.symm (b,w))).1 then _ else _) = _
  simp

theorem norm_join (x y : State n) : ‖join x y‖^2 = ‖x‖^2 + ‖y‖^2 := by
  rw [PiLp.norm_sq_eq_of_L2,← Equiv.sum_comp split.symm (fun w => ‖join x y w‖^2),
    Fintype.sum_prod_type,Fintype.sum_bool]
  simp [join_at,add_comm,PiLp.norm_sq_eq_of_L2]

theorem dist_join (x y z : State n) : dist (join x z) (join y z) = dist x y := by
  have diff : join x z - join y z = join (x-y) 0 := by
    ext w
    simp only [join,PiLp.sub_apply,WithLp.ofLp_toLp]
    split <;> simp
  rw [dist_eq_norm,dist_eq_norm,diff]
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  simp [norm_join]

def before (n : ℕ) : Fin n ↪ Fin (n+1) := ⟨Fin.castSucc,Fin.castSucc_injective _⟩

def appendTag (A : Circuit n) : Circuit (n+1) := place (before n) A

@[simp] theorem appendTag_length (A : Circuit n) : (appendTag A).length = A.length :=
  place_length _ _

theorem tagged_run (A : Circuit n) (x y : State n) :
    eval (appendTag A) (join x y) = join (eval A x) (eval A y) := by
  ext w
  have h : slice (before n) w (join x y) = if (split w).1 then y else x := by
    ext a
    have f : split (fill (before n) w a) = ((split w).1,a) :=
      Prod.ext (fill_outside _ _ _ _ (by
        rintro ⟨i,e⟩
        exact (Fin.castSucc_lt_last i).ne e))
        (funext (fill_apply _ _ _))
    change join x y (fill (before n) w a) = _
    simp only [join,WithLp.ofLp_toLp,f]
    split <;> rfl
  rw [appendTag,eval_place,h]
  change eval A _ (split w).2 = if (split w).1 then _ else _
  split <;> rfl

variable {X Y Z : Type} [Fintype X] [Fintype Y] [Fintype Z]

def first (x : Space (X ⊕ Y)) : Space X := WithLp.toLp 2 (x.ofLp ∘ Sum.inl)
def second (x : Space (X ⊕ Y)) : Space Y := WithLp.toLp 2 (x.ofLp ∘ Sum.inr)

theorem norm_parts (x : Space (X ⊕ Y)) : ‖x‖^2 = ‖first x‖^2 + ‖second x‖^2 := by
  rw [PiLp.norm_sq_eq_of_L2,Fintype.sum_sum_type,PiLp.norm_sq_eq_of_L2,PiLp.norm_sq_eq_of_L2]
  rfl

theorem norm_first (x : Space (X ⊕ Y)) : ‖first x‖ ≤ ‖x‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [norm_parts x]
  exact le_add_of_nonneg_right (sq_nonneg _)

theorem join_add (x y z w : State n) :
    join (x+y) (z+w) = join x z + join y w := by
  ext i
  simp only [join,PiLp.add_apply,WithLp.ofLp_toLp]
  split <;> rfl

theorem join_smul (c : ℂ) (x y : State n) : join (c • x) (c • y) = c • join x y := by
  ext i
  simp only [join,PiLp.smul_apply,WithLp.ofLp_toLp]
  split <;> rfl

def pack (E : Space X →ₗᵢ[ℂ] State n) (F : Space Y →ₗᵢ[ℂ] State n)
    (G : Space Z →ₗᵢ[ℂ] State n) : Space (X ⊕ Y ⊕ Z) →ₗᵢ[ℂ] State (n+2) where
  toFun z := join (join (E (first z)) 0) (join (F (first (second z))) (G (second (second z))))
  map_add' x y := by
    change join (join (E (first x + first y)) 0)
      (join (F (first (second x) + first (second y)))
        (G (second (second x) + second (second y)))) = _
    simp only [map_add,← join_add,add_zero]
  map_smul' c x := by
    change join (join (E (c • first x)) 0)
      (join (F (c • first (second x))) (G (c • second (second x)))) = _
    simp only [map_smul,← join_smul,smul_zero,RingHom.id_apply]
  norm_map' x := by
    apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    change ‖join (join (E (first x)) 0)
      (join (F (first (second x))) (G (second (second x))))‖^2 = _
    rw [norm_parts x,norm_parts (second x)]
    simp [norm_join]

end Fourier.CliffordT.FlagPair

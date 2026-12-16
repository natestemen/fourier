import Fourier.OpenThinData

/-!
# The old column permutations in the matching assignment

The endpoint-free assignment still lists all permutations of a run's
old column letters. Its character is exactly the one that occurred in
the relative endpoint calculation. We prove this on the physical
assignment coefficients, including any multiplicities of routes.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid
open Young Young.SignedInduction
variable {m n k t : ℕ}

theorem image_transpose (a b : Fin n) :
    image (Equiv.swap a b) = ⇑(Equiv.swap a.val b.val) := by
  funext i
  by_cases lt : i < n
  · let u : Fin n := ⟨i,lt⟩
    rw [show image (Equiv.swap a b) i = _ from image_at _ u]
    simp only [Equiv.swap_apply_def,Fin.ext_iff,u]
    split_ifs <;> rfl
  · rw [image_ge _ (by omega),Equiv.swap_apply_of_ne_of_ne (by omega) (by omega)]

theorem wire_swap (a : Young.Cut.Mask m k) (lo : m ≤ t) (hi : t+1 < m+k) :
    ∃ a' : Young.Cut.Mask m k, wire a' = wire a ∘ Equiv.swap t (t+1) := by
  let i : Fin (m+k) := ⟨t,by omega⟩
  let j : Fin (m+k) := ⟨t+1,hi⟩
  have tail : Young.Cut.Tail m k (Equiv.swap i j) := by
    intro u
    apply Equiv.swap_apply_of_ne_of_ne <;> simp only [ne_eq,Fin.ext_iff,i,j,Fin.val_castAdd] <;> omega
  refine ⟨_,(wire_rename a tail).trans ?_⟩
  rw [image_transpose]

theorem wire_commute (a : Young.Cut.Mask m k) (hi : m+k ≤ t) :
    wire a ∘ Equiv.swap t (t+1) = Equiv.swap t (t+1) ∘ wire a := by
  funext i
  have fixed : wire a t = t := image_ge _ hi
  have next : wire a (t+1) = t+1 := image_ge _ (by omega)
  by_cases ht : i = t
  · subst i
    simp [fixed,next]
  by_cases hu : i = t+1
  · subst i
    simp [fixed,next]
  have inj : Function.Injective (wire a) := image_injective _
  rw [Function.comp_apply,Equiv.swap_apply_of_ne_of_ne ht hu,Function.comp_apply,
    Equiv.swap_apply_of_ne_of_ne (fun e => ht (inj (e.trans fixed.symm)))
      (fun e => hu (inj (e.trans next.symm)))]

end Fourier.RectangleSchedule.UnitGrid

namespace Fourier.RectangleSchedule.Geometry.ColumnStart
open UnitGrid Young Young.SignedInduction Edge DiagramWindow
variable {r q j t : ℕ} {g : Geometry} (x : g.ColumnStart r q j)
  (s : g.Opposite r q) (hj : j < q)

theorem shuffle_swap {a a' : Young.Cut.Mask (x.old 0).card x.widthOld}
    (lo : (x.old 0).card ≤ t) (hi : t+1 < x.live.card)
    (eq : wire a' = wire a ∘ Equiv.swap t (t+1))
    (b : Young.Cut.Mask (x.old r).card (g.capacity (col j))) :
    x.shuffle s hj a' b = ((g.sign (col j)).phase : ℂ) * x.shuffle s hj a b := by
  let i : Fin x.live.card := ⟨t,by omega⟩
  let k : Fin x.live.card := ⟨t+1,hi⟩
  let p := fun a : Young.Cut.Mask (x.old 0).card x.widthOld =>
    Stream.recast (x.widthOld_eq hj).symm (Young.Cut.base a)
  have e : p a' = p a * Equiv.swap i k := by
    apply image_inj
    funext v
    unfold p
    rw [image_mul,image_recast,image_recast,image_transpose]
    exact congrFun eq v
  change x.place s hj (p a') b / _ = _ * (x.place s hj (p a) b / _)
  rw [e,mul_div_assoc']
  exact congrArg (· / Law.root x.widthOld) ((x.signed_place s hj b) (p a) i k lo rfl)


private theorem rebase_scale {m n k : ℕ} (e : m = n) (f h : Young.Cut.Mask m k → ℂ)
    (c : ℂ) (eq : ∀ b, f b = c * h b) (b : Young.Cut.Mask n k) :
    rebase e f b = c * rebase e h b := by subst n;exact eq _

theorem shuffleAt_swap {K R : YoungDiagram} (ek : K = x.old 0) (er : R = x.live)
    {a a' : Young.Cut.Mask K.card (R.card-K.card)}
    (lo : K.card ≤ t) (hi : t+1 < R.card)
    (eq : wire a' = wire a ∘ Equiv.swap t (t+1)) (b : g.Slots j) :
    x.shuffleAt s hj ek er a' b =
      ((g.sign (col j)).phase : ℂ) * x.shuffleAt s hj ek er a b := by
  subst K R
  exact rebase_scale (x.rank_eq hj) _ _ _ (x.shuffle_swap s hj lo hi eq) b

end Fourier.RectangleSchedule.Geometry.ColumnStart

namespace Fourier.RectangleSchedule.Geometry.Inbound
open UnitGrid Young Young.SignedInduction Edge Strip
variable {r q i j t : ℕ} {g : Geometry} (s : g.Opposite r q) (x : g.OpenInput r q)

theorem scatter_swap (hi : i < q) (lo : (chain x i).card ≤ t)
    (up : t+1 < (chain x (i+1)).card) {j : ℕ} (hj : j ≤ i)
    (y : g.Seam r q j) (h : Fits x y) (a a' : Short x j)
    (eq : wire a' = wire a ∘ Equiv.swap t (t+1)) (b : g.Pending q j) :
    scatter s x y h a' b = ((g.sign (col i)).phase : ℂ) * scatter s x y h a b := by
  have lt := hj.trans_lt hi
  obtain ⟨⟨c,d⟩,rfl⟩ := (combine x lt).surjective a
  obtain ⟨⟨u,v⟩,rfl⟩ := (g.joinMask lt).surjective b
  rw [combine,wire_chain] at eq
  rcases hj.eq_or_lt with e|le
  · subst j
    obtain ⟨d',hd⟩ := wire_swap d lo (up.trans_eq (advance x hi))
    have e : a' = combine x hi (c,d') := by
      apply wire_injective
      rw [combine,wire_chain,hd,eq,Function.comp_assoc]
    rw [e,scatter_step,scatter_step]
    have h' := (g.openSeam r hi y).shuffleAt_swap s hi (h.low hi) (h.high hi) lo up hd v
    rw [show atom s x hi y h d' v = _ * atom s x hi y h d v from h',mul_assoc]
  · have left := (advance x lt).ge.trans ((mono x le hi.le).trans lo)
    have right := up.trans_le ((mono x hi le_rfl).trans_eq (congrArg YoungDiagram.card (final x)))
    obtain ⟨c',hc⟩ := wire_swap c ((mono x le hi.le).trans lo)
      (right.trans_eq (length x lt))
    have e : a' = combine x lt (c',d) := by
      apply wire_injective
      rw [combine,wire_chain,hc,eq,Function.comp_assoc,Function.comp_assoc,wire_commute d left]
    rw [e,scatter_step,scatter_step,scatter_swap hi lo up le _ (h.next s lt) c c' hc u]
    ring
termination_by i-j
decreasing_by omega


def weighted (F : (ℕ → ℕ) → ℂ) := ∑ b, assignment s x b * F (wire b)

theorem weighted_swap (hi : i < q) (lo : (chain x i).card ≤ t)
    (up : t+1 < (chain x (i+1)).card) (F : (ℕ → ℕ) → ℂ) :
    weighted s x (fun f => F (Equiv.swap t (t+1) ∘ f)) =
      ((g.sign (col i)).phase : ℂ) * weighted s x F := by
  let a : Short x 0 := emptyMask _ _
  have bot := (mono x (Nat.zero_le i) hi.le).trans lo
  have top := up.trans_le ((mono x hi le_rfl).trans_eq (congrArg YoungDiagram.card (final x)))
  obtain ⟨a',he⟩ := wire_swap a bot (top.trans_eq (length x (Nat.zero_le q)))
  have hh := routing_test s x a' F
  rw [he,show wire a = id from wire_emptyMask _ _,Function.id_comp] at hh
  refine hh.symm.trans ?_
  rw [weighted,Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro b _
  rw [← mul_assoc]
  exact congrArg (· * F (wire b)) (scatter_swap s x hi lo up (Nat.zero_le _) _
    (initialFits x) a a' he b)

private theorem locate {t i : ℕ} (lo : (chain x 0).card ≤ t) (hi : t < (chain x i).card) :
    ∃ j < i, (chain x j).card ≤ t ∧ t < (chain x (j+1)).card := by
  induction i with
  | zero => omega
  | succ i ih =>
    by_cases h : t < (chain x i).card
    · obtain ⟨j,a,b,c⟩ := ih h
      exact ⟨j,by omega,b,c⟩
    exact ⟨i,by omega,by omega,hi⟩

theorem weighted_action (d : Orientation) (uniform : ∀ i < q, g.sign (col i) = d)
    (p : GroupN g.right.card) (hp : Stable (fun i => (chain x i).card) q p)
    (F : (ℕ → ℕ) → ℂ) :
    weighted s x (fun f => F (image p ∘ f)) = (d.character p : ℂ) * weighted s x F := by
  induction p using PermLift.induction_ascent with
  | one =>
    rw [image_id];cases d <;> simp [Orientation.character]
  | step p a b adj asc ih =>
    obtain ⟨t,ht,lo,up⟩ := locate x (hp.earlier adj asc)
      (a.isLt.trans_eq (congrArg YoungDiagram.card (final x).symm))
    have high := (hp.together adj asc _ ht).mp up
    have hs : d.character (p * Equiv.swap a b) = d.phase * d.character p := by
      cases d <;> simp [Orientation.character,Orientation.phase,
        Equiv.Perm.sign_swap (show a ≠ b by omega)]
    have eq : image (p * Equiv.swap a b) = image p ∘ Equiv.swap a.val (a.val+1) := by
      rw [adj,← image_transpose]; exact funext fun _ => image_mul _ _ _
    rw [eq,hs,Complex.ofReal_mul,mul_assoc,← ih (hp.unswap adj asc)]
    rw [← adj] at high
    have h := weighted_swap s x ht lo high (fun f => F (image p ∘ f))
    rw [uniform t ht] at h
    exact h
end Fourier.RectangleSchedule.Geometry.Inbound

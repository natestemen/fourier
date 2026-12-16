import Fourier.PrimaryFixed
import Fourier.OpenCompression

/-!
# A stable exchange on a skew wave

A tableau wave depending only on the boxes after a cut retains this
property under any permutation of a later interval. The argument uses
the individual Young generators and includes the blocked case.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Young.StripSeed Contents Carrier.Circuit Word Equiv
variable {n m a k : ℕ} {B : Shape n} {u : Tableau B → ℂ}

def Skew (m : ℕ) (u : Tableau B → ℂ) : Prop :=
  ∀ P Q, (∀ i : Fin n, m ≤ i.val → P.box i = Q.box i) → u P = u Q

theorem adjacent (u : Tableau B → ℂ) {i j : Fin n} (e : i.val+1 = j.val) (P : Tableau B) :
    acts B (Equiv.swap i j) u P =
      ((gap i j (eigen B P))⁻¹ : ℝ) * u P +
        if h : P.box i < P.box j then 0 else
          (mix (gap i j (eigen B P)) : ℂ) * u (P.exchange i j e h) := by
  simp only [acts,representation_swap B _ _ e,generator,Matrix.of_apply,Complex.ofReal_add,
    apply_ite Complex.ofReal,Complex.ofReal_zero,add_mul,ite_mul,zero_mul,Finset.sum_add_distrib,
    Finset.sum_ite_eq,Finset.mem_univ,if_true]
  split
  · rename_i h
    simp [blocked e P h]
  · rename_i h
    simp_rw [← exchange_word P e h,(eigen_injective B).eq_iff]
    simp

theorem Skew.swap (s : Skew m u) {i j : Fin n} (lo : m ≤ i.val) (e : i.val+1 = j.val) :
    Skew m (acts B (Equiv.swap i j) u) := by
  intro P Q eq
  have hj : m ≤ j.val := by omega
  have gapEq : gap i j (eigen B P) = gap i j (eigen B Q) := by
    simp only [gap,eigen,Tableau.content,eq i lo,eq j hj]
  rw [adjacent u e,adjacent u e,gapEq,s P Q eq]
  split <;> split
  · rfl
  · rename_i h f; exact (f (by rwa [← eq i lo,← eq j hj])).elim
  · rename_i h f; exact (h (by rwa [eq i lo,eq j hj])).elim
  · apply congrArg (_ * u Q + ·)
    apply congrArg (_ * ·)
    apply s
    intro l hl
    rw [Tableau.exchange_box,Tableau.exchange_box]
    apply eq
    simp only [Equiv.swap_apply_def]
    split_ifs <;> omega

theorem Skew.interval (s : Skew m u) (fit : a+k ≤ n) (lo : m ≤ a) (p : GroupN k) :
    Skew m (young B (Benes.put a fit p) u) := by
  change Skew m (acts B ((band a n k fit).embed p) u)
  induction p using PermLift.induction generalizing u with
  | one =>
    have h : acts B (1 : GroupN n) u = u := by
      funext X
      simp [acts,(representation n).one,Matrix.one_apply,apply_ite Complex.ofReal,ite_mul]
    rw [map_one,h];exact s
  | step p i j e ih =>
    rw [map_mul,Strip.Interval.embed_swap,acts_mul]
    exact ih (s.swap (lo.trans (Nat.le_add_right _ _)) ((band a n k fit).adj i j e))

theorem Skew.exchange (s : Skew m u) (P : Plan n) (lo : m ≤ P.a) :
    Skew m (young B P.perm u) :=
  s.interval (Benes.width_fit P) lo _

end Fourier.Primary

import Fourier.StaircaseCauchyLoader

/-!
# Moving ranks to coordinates by one two-way gather

Store the same XOR mask under the two ends of each transposition.
The sorted gather answers any multiset of raw requests. Its output is
unchanged by the exchange, so its literal inverse clears every answer.
Neither a serial scan for every particle nor a clean-source assumption
is required.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare Fmm.Rect
open Exterior.Batch
open Fmm.Square.Pulse (atLabel isometry)

namespace Exchange
variable {I T : Type} {n h m c k q : ℕ}
    (pair : (I ⊕ I) ↪ Bits n)

def swap (x : Bits n) :=
  if e : ∃ i, pair i = x then pair (Classical.choose e).swap else x

theorem swap_at (i : I ⊕ I) : swap pair (pair i) = pair i.swap := by
  have e : ∃ j, pair j = pair i := ⟨_,rfl⟩
  rw [swap,dif_pos e,pair.injective (Classical.choose_spec e)]

theorem swap_off (x : Bits n) (e : ∀ i, x ≠ pair i) : swap pair x = x :=
  dif_neg (fun ⟨i,hi⟩ => e i hi.symm)

theorem twice : Function.Involutive (swap pair) := by
  intro x
  by_cases e : ∃ i, pair i = x
  · obtain ⟨i,rfl⟩ := e
    rw [swap_at,swap_at,Sum.swap_swap]
  · simp [swap,e]

theorem swap_iso : (atLabel (swap pair))ᴴ * atLabel (swap pair) = 1 :=
  isometry _ (twice pair).injective

def delta (x : Bits n) : Bits n := fun i => x i ^^ swap pair x i

theorem changed (x : Bits n) : mask (Function.Embedding.refl _) x (delta pair x) = swap pair x := by
  funext i
  rw [mask,show ∀ b c : Bits n, fill (Function.Embedding.refl _) b c i = c i from
    fun _ _ => fill_apply _ _ _ i]
  simp [delta]

theorem stable (x : Bits n) :
    delta pair (mask (Function.Embedding.refl _) x (delta pair x)) = delta pair x := by
  rw [changed]
  funext i
  simp only [delta,twice pair x,Bool.xor_comm]

variable (B : Gather.Bank m c h n n) (ix : Fin k ↪ Fin (2^h))

def loader : Loader m (Gather.Bank.last h n n c) k n :=
  ⟨B.result.tape,fun i => B.result.reg (Gather.ask (ix i))⟩

def cost (c k h n : ℕ) := c + 50*2^h*(h+1)^2*(n+n+1) + k*n

def word (E : LaneMap T n m k) (space : m + cost c k h n ≤ q) :=
  applyMask E (Function.Embedding.refl _) (loader B ix)
    (show m + Gather.Bank.last h n n c + k*n ≤ q by
      have := Gather.Bank.price h n n c
      unfold cost at space
      omega)

theorem price (E : LaneMap T n m k) (space : m + cost c k h n ≤ q) :
    (word B ix E space).length ≤ 60*cost c k h n := by
  rw [word,mask_price]
  have e := (loader B ix).price
  have t := Gather.Bank.price h n n c
  unfold cost
  omega

/-- One record at each endpoint, with arbitrary zero-value padding. -/
structure Stores (pos : (I ⊕ I) ↪ Fin (2^h)) (x : Bits m) : Prop where
  zero : B.tape.values x B.z = false
  one : B.tape.values x B.one = true
  key : ∀ i, B.tape.values x ∘ B.source (pos i) = pair i
  data : ∀ i, B.tape.values x ∘ B.val (pos i) = delta pair (pair i)
  pad : ∀ j, j ∉ Set.range pos → B.tape.values x ∘ B.val j = fun _ => false

variable {pair B} {pos : (I ⊕ I) ↪ Fin (2^h)} {x : Bits m}

theorem Stores.answer (ok : Stores pair B pos x) (i : Fin k) :
    (loader B ix).answer x i = delta pair (B.tape.values x ∘ B.request (ix i)) := by
  apply Digit.value_injective
  change B.result.number x (Gather.ask (ix i)) = _
  rw [B.query x ok.zero ok.one]
  apply Eq.trans _ (Nat.mod_eq_of_lt (value_lt _))
  apply congrArg (· % 2^n)
  let y := B.tape.values x ∘ B.request (ix i)
  have off (j) (dead : j ∉ Set.range pos) : Arithmetic.read B.tape (B.val j) x = 0 := by
    rw [Arithmetic.read,ok.pad j dead]
    simp [value_sum]
  by_cases e : ∃ j, pair j = y
  · obtain ⟨j,hj⟩ := e
    rw [Finset.sum_eq_single (pos j)]
    · rw [ok.key,if_pos hj,Arithmetic.read,ok.data,hj]
    · intro l _ ne
      by_cases hl : l ∈ Set.range pos
      · obtain ⟨u,rfl⟩ := hl
        rw [ok.key]
        exact if_neg (fun t => ne (congrArg pos (pair.injective (t.trans hj.symm))))
      · simp [off _ hl]
    · simp
  · have d : delta pair y = fun _ => false := by
      funext j
      simp only [delta,swap,dif_neg e,Bool.xor_self]
    rw [show delta pair _ = _ from d,Finset.sum_eq_zero]
    · simp [value_sum]
    intro l _
    by_cases hl : l ∈ Set.range pos
    · obtain ⟨u,rfl⟩ := hl
      rw [ok.key]
      exact if_neg (fun t => e ⟨_,t⟩)
    · simp [off _ hl]

variable [Fintype T] (E : LaneMap T n m k)

theorem runs (space : m + cost c k h n ≤ q) (fit : m ≤ q)
    (records : ∀ t z, Stores pair B pos (E.encode (t,z)))
    (asks : ∀ t z i, B.tape.values (E.encode (t,z)) ∘ B.request (ix i) = z i) :
    Runs (Particle.common E fit) (Particle.common E fit)
      (word B ix E space) (atLabel (swap pair)) 0 := by
  have eq : mutate (Function.Embedding.refl _) (delta pair) = swap pair :=
    funext (changed pair)
  rw [← eq,word]
  apply mask_runs E _ _ _ _ _ (stable pair)
  intro t z i
  rw [Stores.answer ix (records t z),asks]

end Exchange
end Fourier.Staircase.Cauchy

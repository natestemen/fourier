import Fourier.StaircaseEndCompiled
import Fourier.StaircaseEndStream
import Fourier.StaircaseMeetingPrice

/-!
# Common workspace for the two endpoint traversals

The whole compact processor remains live during expansion. The saved
list and search scratch occur only once, regardless of the number of
lines, coordinate slots, or exterior sectors.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Budget
open Sweep Sweep.Mobile.MeetingEdge Cauchy.Cuts.Runs Peel CliffordT CliffordT.Synthesis

variable {N p t b r q j k c h w : ℕ}

def extra (N p t b c h : ℕ) :=
  h + 5*carrier N b + one (allocation N p t b) + Unsigned.budget c N p b

abbrev processor (N p t b j k c h : ℕ) := Profile.width N p b j k (extra N p t b c h)
abbrev total (N p t b j k c h : ℕ) := Site.fullSize b (processor N p t b j k c h)

theorem store (N b : ℕ) : storeSize b ≤ carrier N b := by
  unfold carrier tagWidth
  omega

theorem bits (N b : ℕ) : bitReserve b ≤ carrier N b :=
  (Nat.le_add_right _ _).trans (store N b)

variable (R : Shelf (allocation N p t b) b r q)

theorem record : R.width ≤ 6*carrier N b := by
  have base : 20*b*(allocation N p t b).d ≤ 5*carrier N b := by
    have h : 4*b*(sizeBits N+3) ≤ carrier N b := Nat.le_add_right _ _
    change 20*b*(2+sizeBits N) ≤ _
    apply le_trans _ (Nat.mul_le_mul_left 5 h)
    rw [show 5*(4*b*(sizeBits N+3)) = 20*b*(sizeBits N+3) by ring]
    exact Nat.mul_le_mul_left _ (by omega)
  exact R.size.trans ((Nat.add_le_add (bits N b) base).trans_eq (by ring))

theorem space (j k c h : ℕ) :
    Stream.extent R h (Unsigned.budget c N p b) ≤ total N p t b j k c h := by
  have := record R
  have := store N b
  unfold total processor Profile.width allowance extra Site.fullSize Stream.extent
  omega

theorem fits (j k c h : ℕ) : h+R.width ≤ total N p t b j k c h := by
  apply le_trans _ (space R j k c h)
  unfold Stream.extent
  omega

def encoder (j c : ℕ) (A : Boolean.Job (storeSize b) (h+R.width)) (le : A.size ≤ k) :
    Stream.Encoder R h (Unsigned.budget c N p b) (total N p t b j k c h) where
  compress := A
  querySpace := space R j k c h
  compressSpace := by
    have := record R
    have := store N b
    unfold total processor Profile.width allowance extra Site.fullSize
    omega

def scale (N p b j : ℕ) := Public.scale j^5*(Nat.sqrt (2*b)+1)*(sizeBits N+p)^5

theorem leading (N p t b : ℕ) :
    one (allocation N p t b) ≤ 4*(Nat.sqrt (2*b)+1)*(sizeBits N+p) := by
  have h : 2 ≤ sizeBits N := Nat.le_add_right _ _
  let a := allocation N p t b
  have e : a.d ≤ 2*(sizeBits N+p) := by change 2+sizeBits N ≤ _;omega
  have g : a.d ≤ a.K*a.d := Nat.le_mul_of_pos_left _ a.positive
  have u : a.d+(a.K-1)*(2*a.d) ≤ 2*a.K*a.d := by
    rw [show (a.K-1)*(2*a.d) = 2*((a.K-1)*a.d) by ring,
      Nat.sub_mul,one_mul,Nat.mul_assoc]
    omega
  apply u.trans
  apply (Nat.mul_le_mul_left (2*a.K) e).trans_eq
  rw [show a.K = Nat.sqrt (2*b)+1 from rfl]
  ring

theorem small_power {d : ℕ} (N p b j : ℕ) (le : d ≤ 5) :
    (Nat.sqrt (2*b)+1)*(sizeBits N+p)^d ≤ scale N p b j := by
  have h : 2 ≤ sizeBits N := Nat.le_add_right _ _
  have s : 1 ≤ Public.scale j := Nat.le_add_left _ _
  exact Nat.mul_le_mul (Nat.le_mul_of_pos_left _ (one_le_pow₀ s))
    (Nat.pow_le_pow_right (by omega) le)

theorem overhead (N p t b j c : ℕ) :
    one (allocation N p t b) + Unsigned.budget c N p b ≤ (4+40000*c)*scale N p b j := by
  have u := small_power N p b j (show 1 ≤ 5 by decide)
  rw [pow_one] at u
  rw [Nat.add_mul,Unsigned.budget, Nat.mul_assoc (40000*c)]
  exact Nat.add_le_add ((leading _ _ _ _).trans (by
    rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ u))
    (Nat.mul_le_mul_left _ (small_power _ _ _ _ (by decide)))

theorem work {N b : ℕ} (large : b ≤ 2*N) (p t j k c h : ℕ) :
    total N p t b j k c h ≤ h+k + (12+9*overheadRate)*b*(sizeBits N+p) +
      (10^23+33705+40000*c)*scale N p b j := by
  apply (Profile.shared large p j k (extra N p t b c h)).trans
  have s := Nat.mul_le_mul_left 5 (carrier_size large p)
  have u := overhead N p t b j c
  unfold extra
  unfold scale at *
  linarith only [s,u]

theorem work_bound (K : Routine) (ht : t ≤ (N+1)^j) (large : b ≤ 2*N) (p k c w : ℕ) :
    total N p t b j k c (Mobile.capacity N p t b j w) ≤
      w+k + (24+13*overheadRate)*b*(sizeBits N+p) +
      (10^32+2*10^23+67406+40000*c)*scale N p b j := by
  apply (work large p t j k c _).trans
  have s := le_trans (Nat.le_add_right _ _) (Mobile.space K ht large w (p := p))
  unfold scale at *
  linarith only [s]

end Fourier.Staircase.Profile.EdgeScan.Budget

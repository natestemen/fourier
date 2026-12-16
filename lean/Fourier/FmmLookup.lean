import Fourier.FmmLookupKeys
import Fourier.BooleanSigned

/-!
# One literal moment-sharing circuit

The array has two padded runs of length 2^h. Each active cloud point
has one position in the first run, and its partner query occupies the
same position in the second. All other summands are zero. Keys include
the parent guard. Payloads have W+2 bits, and are interpreted as signed
integers only after the complete modular scan.
-/

namespace Fourier.Fmm.Shared
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open Compare Finset
variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  {h n k w : ℕ} {S : Strict a X Y}

structure Positions (S : Strict a X Y) (h : ℕ) where
  point : ℕ → ℕ
  charge : ℕ → ℤ
  pos : (X ⊕ Y) ↪ Fin (2^h)
  active : ∀ j, point (pos j) = Evaluator.point S.x S.y j
  sign : ∀ j, charge (pos j) = Evaluator.charge j
  pad : ∀ i : Fin (2^h), i ∉ Set.range pos → charge i = 0
  grid : ∀ i < 2^h, point i < 2^a.d
  sorted : ∀ i j, i < j → j < 2^h → point i ≤ point j

def src (i : Fin (2^h)) : Fin (2*2^h) := ⟨i,by omega⟩
def dst (i : Fin (2^h)) : Fin (2*2^h) := ⟨2^h+i,by omega⟩

theorem src_inj : Function.Injective (src (h := h)) :=
  fun _ _ e => Fin.ext (congrArg (fun i : Fin (2*2^h) => i.val) e)

variable (p : Positions S h) (b : Band a.d) (r : Fin (a.p+1))
  (head : Fin (a.d+4+1) → Fin w) (data : Fin (a.W+1+1) → Fin w)

structure Packed (v : ℕ → Bits w) : Prop where
  low : ∀ i < 2^h, Frame.requested head (v i) = false
  high : ∀ i < 2^h, Frame.requested head (v (2^h+i)) = true
  source : ∀ i < 2^h, Frame.primary head (v i) = b.sourceKey (p.point i)
  target : ∀ i < 2^h, Frame.primary head (v (2^h+i)) = b.requestKey (p.point i)
  weight : ∀ i < 2^h, (Frame.payload data (v i):ℤ) ≡
    p.charge i * b.localOffset (p.point i)^r.val [ZMOD 2^(a.W+1+1)]
  zero : ∀ i < 2^h, Frame.payload data (v (2^h+i)) = 0

namespace Packed
variable {p b r head data} {v : ℕ → Bits w} (B : Packed p b r head data v)
include B

theorem lo : Comparator.Ordered (Frame.key head) id v (2^h) := by
  intro i j ij hj
  rw [←Frame.packed]
  simp only [id_eq,Comparator.rank,B.low i (by omega),B.low j hj,
    B.source i (by omega),B.source j hj]
  have := b.sourceKey_mono (p.sorted i j ij hj)
  omega

theorem hi : Comparator.Ordered (Frame.key head) (Comparator.upper id (2^h)) v (2^h) := by
  intro i j ij hj
  rw [←Frame.packed]
  simp only [Comparator.upper,id_eq,Comparator.rank,B.high i (by omega),B.high j hj,
    B.target i (by omega),B.target j hj]
  have := b.requestKey_mono (p.sorted i j ij hj)
  omega

theorem request_zero (i : ℕ) (hi : i < 2*2^h) (e : Frame.requested head (v i) = true) :
    Frame.payload data (v i) = 0 := by
  by_cases h' : i < 2^h
  · rw [B.low _ h'] at e; contradiction
  · rw [show i = 2^h + (i-2^h) by omega]
    exact B.zero _ (by omega)

theorem collected (j : Fin (2^h)) :
    ((∑ i : Fin (2*2^h), if Frame.primary head (v i) = Frame.primary head (v (dst j))
        then Frame.payload data (v i) else 0 : ℕ):ℤ) ≡
      Evaluator.moment S.x S.y a b (p.point j) r.val [ZMOD 2^(a.W+1+1)] := by
  let t := fun i : Fin (2*2^h) =>
    if Frame.primary head (v i) = Frame.primary head (v (dst j))
      then (Frame.payload data (v i):ℤ) else 0
  let u := fun i : Fin (2*2^h) =>
    if i.val < 2^h then
      if b.Link (p.point j) (p.point i) then p.charge i * b.localOffset (p.point i)^r.val else 0
    else (0:ℤ)
  have e : Evaluator.moment S.x S.y a b (p.point j) r.val = ∑ i, u i := by
    rw [Evaluator.moment,Evaluator.support,sum_filter]
    refine Fintype.sum_of_injective (src ∘ p.pos) (src_inj.comp p.pos.injective) _ u ?_ ?_
    · intro i ni
      unfold u
      split
      · rename_i hi
        have np : (⟨i,hi⟩ : Fin (2^h)) ∉ Set.range p.pos := by
          rintro ⟨l,hl⟩
          exact ni ⟨l,congrArg src hl⟩
        simp [show p.charge i = 0 from p.pad ⟨i,hi⟩ np]
      · rfl
    · intro i
      simp [u,src,p.active,p.sign]
  have c (i : Fin (2*2^h)) : t i ≡ u i [ZMOD 2^(a.W+1+1)] := by
    by_cases hi : i.val < 2^h
    · simp only [t,u,if_pos hi,dst,B.source _ hi,B.target _ j.isLt,Int.ofNat_inj,
        Band.match_iff]
      split
      · exact B.weight _ hi
      · exact Int.ModEq.refl _
    · have hz : Frame.payload data (v i) = 0 := by
        rw [show i.val = 2^h + (i.val-2^h) by omega]
        exact B.zero _ (by omega)
      simp [t,u,hi,hz]
  rw [e,Nat.cast_sum]
  simp only [apply_ite ((↑) : ℕ → ℤ),Nat.cast_zero]
  change ∑ i, t i ≡ ∑ i, u i [ZMOD 2^(a.W+1+1)]
  rw [Int.modEq_iff_dvd,←Finset.sum_sub_distrib]
  exact Finset.dvd_sum (fun i _ => Int.modEq_iff_dvd.mp (c i))

end Packed

variable (f : Arithmetic.Frame n k w) (z : Fin (n+k)) (x : Bits n)

theorem physical (hz : f.tape.values x z = false) (B : Packed p b r head data (f.bits x))
    (j : Fin (2^h)) :
    Signed.val (Frame.block ((Frame.merged head data h f z).answers (2*2^h) x) (dst j)) =
      Evaluator.moment S.x S.y a b (p.point j) r.val := by
  apply Signed.unique (Signed.range _)
  · have hm := Integer.moment_bound S b (p.point j) r.val (by omega)
    unfold Integer.Fits at hm
    unfold Signed.Fits
    have he : |Evaluator.moment S.x S.y a b (p.point j) r.val| ≤ (2:ℤ)^a.W := by
      rw [←Int.natCast_natAbs]
      exact_mod_cast hm
    rw [pow_succ]
    have := abs_le.mp he
    have : 0 < (2:ℤ)^a.W := by positivity
    omega
  refine (Signed.residue _).trans (Int.ModEq.trans ?_ (B.collected j))
  rw [Frame.merged_lookup head data h f z x hz B.lo B.hi B.request_zero (dst j)
      (B.high j j.isLt),Int.natCast_emod,Nat.cast_pow,Nat.cast_ofNat]
  unfold Int.ModEq
  rw [Int.emod_emod]

end Fourier.Fmm.Shared
